
!pip -q install yfinance scikit-learn

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

plt.rcParams["figure.figsize"] = (11, 4)
np.random.seed(0)


# ------------------------
# 1) Data download
# ------------------------
def download_close(tickers, start, end):
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
    close = close.dropna()
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    return close

tickers = ["AAPL", "MSFT", "SBUX"]  # change universe here
start_all = "2015-01-01"
end_all   = "2025-01-01"

close_all = download_close(tickers, start_all, end_all)
print("Close shape:", close_all.shape)

close_all.plot(title="Close Prices (Yahoo Finance)")
plt.show()


# ------------------------
# 2) Market regimes (period splits)
# ------------------------
# You can add more regimes if you want.
REGIMES = {
    "stable_pre_covid": {"train": ("2015-01-01", "2019-12-31"), "test": ("2020-01-01", "2020-12-31")},
    "post_covid":       {"train": ("2020-01-01", "2021-12-31"), "test": ("2022-01-01", "2022-12-31")},
}

def slice_by_dates(df, d0, d1):
    return df.loc[pd.to_datetime(d0):pd.to_datetime(d1)].copy()

# pick one regime to run
REGIME_NAME = "stable_pre_covid"
train_start, train_end = REGIMES[REGIME_NAME]["train"]
test_start,  test_end  = REGIMES[REGIME_NAME]["test"]

close_train = slice_by_dates(close_all, train_start, train_end)
close_test  = slice_by_dates(close_all, test_start, test_end)

print("Train:", close_train.index.min().date(), "->", close_train.index.max().date(), "| n=", len(close_train))
print("Test: ", close_test.index.min().date(),  "->", close_test.index.max().date(),  "| n=", len(close_test))


# ------------------------
# 3) Features (state input)
# ------------------------
def make_features(close, lookback=20):
    rets = close.pct_change().fillna(0.0)
    vol  = rets.rolling(lookback).std().fillna(0.0)
    mom  = close.pct_change(lookback).fillna(0.0)

    # flatten features: [ret_i, vol_i, mom_i] for each asset i
    X = []
    cols = []
    for t in close.columns:
        X.append(rets[t].values)
        X.append(vol[t].values)
        X.append(mom[t].values)
        cols += [f"{t}_ret", f"{t}_vol", f"{t}_mom"]
    X = np.vstack(X).T  # shape: (T, 3N)
    return X, cols

X_train_raw, feat_cols = make_features(close_train, lookback=20)
X_test_raw,  _         = make_features(close_test, lookback=20)

# fit scaler on TRAIN ONLY (no leakage)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)

print("Feature dim:", X_train.shape[1], "columns:", feat_cols[:6], "...")


# ------------------------
# 4) Action space: target portfolio weights (which stock + how much)
# ------------------------
def make_action_set(n_assets, max_leverage=1.5, allow_short=True, n_actions=81, seed=0):
    """
    Creates a discrete set of portfolio weight vectors.
    Each action is a vector w of length N.
    Constraints:
      - sum(|w|) <= max_leverage
      - if allow_short=False: w >= 0
    We create many random candidates and keep a manageable subset.
    """
    rng = np.random.default_rng(seed)
    actions = []

    while len(actions) < n_actions:
        w = rng.normal(0, 1, size=n_assets)

        if not allow_short:
            w = np.maximum(w, 0.0)

        if np.allclose(w, 0):
            continue

        # normalize to L1=1 then scale to random leverage in (0, max_leverage]
        w = w / (np.sum(np.abs(w)) + 1e-12)
        lev = rng.uniform(0.1, max_leverage)
        w = w * lev

        # (optional) encourage diversification sometimes
        if rng.random() < 0.2:
            w = np.ones(n_assets) / n_assets  # equal weight
            w = w * rng.uniform(0.1, max_leverage)

        actions.append(w)

    return np.array(actions, dtype=np.float64)

ALLOW_SHORT   = True
MAX_LEVERAGE  = 1.5
ACTION_SET    = make_action_set(len(tickers), max_leverage=MAX_LEVERAGE, allow_short=ALLOW_SHORT, n_actions=81)
NUM_ACTIONS   = ACTION_SET.shape[0]

print("Num actions:", NUM_ACTIONS, "| example action:", ACTION_SET[0])


# ------------------------
# 5) Environment: portfolio rebalancing with transaction costs
# ------------------------
class PortfolioEnv:
    """
    State = [features(t), current_weights(optional)]
    Action = choose a target weight vector from ACTION_SET (discrete)
    Step:
      - rebalance from w_old -> w_new
      - apply transaction cost based on turnover
      - portfolio return from asset returns
    Reward options:
      - "return": portfolio return (net)
      - "meanvar": return - lambda_risk * (return^2)
      - "crra": CRRA utility of (1+return)
    """

    def __init__(self, close_df, X_feat, action_set,
                 trading_cost_bps=5.0,
                 reward_type="return",
                 lambda_risk=0.2,
                 gamma_crra=2.0,
                 include_prev_w=True):

        self.close = close_df.values.astype(np.float64)
        self.dates = close_df.index
        self.n_assets = self.close.shape[1]
        self.X = X_feat.astype(np.float64)

        self.action_set = action_set.astype(np.float64)
        self.num_actions = action_set.shape[0]

        self.tc = trading_cost_bps / 10_000.0
        self.reward_type = reward_type
        self.lambda_risk = float(lambda_risk)
        self.gamma_crra = float(gamma_crra)
        self.include_prev_w = include_prev_w

        self.reset()

    def reset(self):
        self.t = 0
        self.w = np.zeros(self.n_assets, dtype=np.float64)  # start in cash (no exposure)
        self.equity = 1.0
        self.equity_curve = [1.0]
        self.daily_returns = []
        self.turnover = []
        return self._get_state()

    def _get_state(self):
        s = self.X[self.t].copy()
        if self.include_prev_w:
            s = np.concatenate([s, self.w], axis=0)
        return s

    def step(self, a_idx):
        # terminal check
        if self.t >= len(self.close) - 2:
            return self._get_state(), 0.0, True, {}

        w_new = self.action_set[int(a_idx)].copy()

        # turnover and trading cost
        to = float(np.sum(np.abs(w_new - self.w)))
        cost = self.tc * to

        # asset returns t->t+1
        p0 = self.close[self.t]
        p1 = self.close[self.t + 1]
        asset_ret = (p1 / p0) - 1.0

        # portfolio return (net of cost)
        port_ret = float(np.dot(w_new, asset_ret)) - cost

        # reward definition
        if self.reward_type == "return":
            reward = port_ret

        elif self.reward_type == "meanvar":
            reward = port_ret - self.lambda_risk * (port_ret ** 2)

        elif self.reward_type == "crra":
            R = max(1e-8, 1.0 + port_ret)
            g = self.gamma_crra
            reward = float(np.log(R)) if abs(g - 1.0) < 1e-12 else float((R ** (1 - g) - 1) / (1 - g))

        else:
            raise ValueError("Unknown reward_type")

        # update equity
        self.equity *= (1.0 + port_ret)
        self.equity_curve.append(self.equity)
        self.daily_returns.append(port_ret)
        self.turnover.append(to)

        # advance
        self.w = w_new
        self.t += 1

        done = (self.t >= len(self.close) - 2)
        info = {"equity": self.equity, "turnover": to, "port_ret": port_ret}
        return self._get_state(), reward, done, info


# ------------------------
# 6) Linear Q model + DQN-style agent (as in RLtrader.ipynb)
# ------------------------
class LinearModel:
    """
    Q(s,:) = s @ W + b
    Shapes:
      s: (D,)
      W: (D, A)
      b: (A,)
    Momentum is optional (can turn off by mu=0).
    """
    def __init__(self, D, A, lr=1e-3, mu=0.0):
        self.W = 0.01 * np.random.randn(D, A)
        self.b = np.zeros(A)
        self.lr = lr
        self.mu = mu
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
        self.losses = []

    def predict(self, s):
        return s @ self.W + self.b

    def partial_fit(self, s, a, target, grad_clip=1.0):
        """
        Update only for chosen action a by minimizing (target - Q(s,a))^2
        Uses gradient clipping for stability.
        """
        q = self.predict(s)
        q_sa = q[a]
        err = target - q_sa
        loss = err * err
        self.losses.append(float(loss))

        # gradients for chosen action column only
        gW = -2.0 * err * s          # shape (D,)
        gb = -2.0 * err              # scalar

        # gradient clipping
        gW = np.clip(gW, -grad_clip, grad_clip)
        gb = float(np.clip(gb, -grad_clip, grad_clip))

        # momentum SGD
        self.vW[:, a] = self.mu * self.vW[:, a] - self.lr * gW
        self.vb[a]    = self.mu * self.vb[a]    - self.lr * gb

        self.W[:, a] += self.vW[:, a]
        self.b[a]    += self.vb[a]

        return float(err), float(loss)


class DQNAgent:
    """
    Epsilon-greedy + TD target:
      y = r + gamma * max_a' Q(s',a')   (if not done)
    """
    def __init__(self, state_dim, num_actions,
                 gamma=0.98,
                 epsilon=1.0,
                 epsilon_min=0.05,
                 epsilon_decay=0.995,
                 lr=1e-3,
                 momentum=0.0,
                 grad_clip=1.0):
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_min = epsilon_min
        self.eps_decay = epsilon_decay
        self.grad_clip = grad_clip

        self.model = LinearModel(state_dim, num_actions, lr=lr, mu=momentum)

    def act(self, s):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.model.b.shape[0])
        return int(np.argmax(self.model.predict(s)))

    def train_step(self, s, a, r, s2, done):
        q2 = self.model.predict(s2)
        target = r if done else (r + self.gamma * float(np.max(q2)))
        td_err, loss = self.model.partial_fit(s, a, target, grad_clip=self.grad_clip)
        return td_err, loss

    def end_episode(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


# ------------------------
# 7) Metrics & helpers
# ------------------------
def max_drawdown(eq):
    eq = np.asarray(eq, dtype=np.float64)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return float(dd.min())

def sharpe(rets, periods=252):
    r = np.asarray(rets, dtype=np.float64)
    if len(r) < 2:
        return 0.0
    v = np.std(r)
    if v < 1e-12:
        return 0.0
    return float(np.mean(r) / v * np.sqrt(periods))

def evaluate_env(env, agent=None, greedy=True):
    s = env.reset()
    done = False
    actions = []
    while not done:
        if agent is None:
            a = np.random.randint(env.num_actions)
        else:
            if greedy:
                a = int(np.argmax(agent.model.predict(s)))
            else:
                a = agent.act(s)
        s, r, done, info = env.step(a)
        actions.append(a)

    eq = np.array(env.equity_curve, dtype=np.float64)
    rets = np.array(env.daily_returns, dtype=np.float64)
    out = {
        "final_equity": float(eq[-1]),
        "cum_return": float(eq[-1] - 1.0),
        "sharpe": sharpe(rets),
        "max_dd": max_drawdown(eq),
        "avg_turnover": float(np.mean(env.turnover)) if len(env.turnover) else 0.0,
        "unique_actions": len(set(actions)),
    }
    return out, eq, rets


# ------------------------
# 8) Run experiments: compare reward definitions + constraints
# ------------------------
EXPERIMENTS = [
    {"name": "ReturnOnly_LongShort_Lev1.5", "reward": "return",  "allow_short": True,  "lev": 1.5},
    {"name": "MeanVar_LongShort_Lev1.5",   "reward": "meanvar", "allow_short": True,  "lev": 1.5},
    {"name": "CRRA_LongOnly_Lev1.0",       "reward": "crra",    "allow_short": False, "lev": 1.0},
]

episodes = 30

results = []

for exp in EXPERIMENTS:
    print("\n==============================")
    print("EXPERIMENT:", exp["name"])
    print("==============================")

    # build action set for this experiment (portfolio strategy definition)
    Aset = make_action_set(
        n_assets=len(tickers),
        max_leverage=exp["lev"],
        allow_short=exp["allow_short"],
        n_actions=81,
        seed=1
    )

    # envs
    env_tr = PortfolioEnv(close_train, X_train, Aset, reward_type=exp["reward"], lambda_risk=0.2, gamma_crra=2.0)
    env_te = PortfolioEnv(close_test,  X_test,  Aset, reward_type=exp["reward"], lambda_risk=0.2, gamma_crra=2.0)

    # agent (linear DQN-style)
    state_dim = env_tr._get_state().shape[0]
    agent = DQNAgent(
        state_dim=state_dim,
        num_actions=Aset.shape[0],
        gamma=0.98,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.98,
        lr=1e-3,
        momentum=0.0,
        grad_clip=1.0
    )

    greedy_curve = []
    td_curve = []

    # training
    for ep in range(episodes):
        s = env_tr.reset()
        done = False
        td_abs = []

        while not done:
            a = agent.act(s)
            s2, r, done, info = env_tr.step(a)
            td_err, loss = agent.train_step(s, a, r, s2, done)
            td_abs.append(abs(td_err))
            s = s2

        agent.end_episode()

        # greedy evaluation on TRAIN (stable learning curve)
        train_eval, eq_tr, _ = evaluate_env(env_tr, agent=agent, greedy=True)
        greedy_curve.append(train_eval["final_equity"])
        td_curve.append(float(np.mean(td_abs)) if len(td_abs) else 0.0)

        print(f"Ep {ep+1:02d}/{episodes} | eps={agent.epsilon:.3f} | "
              f"train_greedy_final={train_eval['final_equity']:.3f} | mean|TD|={td_curve[-1]:.4f}")

    # final evaluations
    train_metrics, eq_train, rets_train = evaluate_env(env_tr, agent=agent, greedy=True)
    test_metrics,  eq_test,  rets_test  = evaluate_env(env_te, agent=agent, greedy=True)

    results.append({
        "experiment": exp["name"],
        "train": train_metrics,
        "test": test_metrics,
        "greedy_curve": greedy_curve,
        "td_curve": td_curve,
        "eq_test": eq_test,
    })

    # plots
    plt.figure()
    plt.plot(greedy_curve)
    plt.title(f"{exp['name']} — Greedy final equity on TRAIN per episode")
    plt.xlabel("Episode")
    plt.ylabel("Final equity")
    plt.show()

    plt.figure()
    plt.plot(td_curve)
    plt.title(f"{exp['name']} — Mean |TD error| per episode")
    plt.xlabel("Episode")
    plt.ylabel("Mean |TD|")
    plt.show()

    plt.figure()
    plt.plot(eq_test)
    plt.title(f"{exp['name']} — Out-of-sample TEST equity curve")
    plt.xlabel("Day")
    plt.ylabel("Equity")
    plt.show()

# summary table
summary_rows = []
for r in results:
    summary_rows.append({
        "experiment": r["experiment"],
        "train_final_equity": r["train"]["final_equity"],
        "train_sharpe": r["train"]["sharpe"],
        "train_max_dd": r["train"]["max_dd"],
        "test_final_equity": r["test"]["final_equity"],
        "test_sharpe": r["test"]["sharpe"],
        "test_max_dd": r["test"]["max_dd"],
        "test_avg_turnover": r["test"]["avg_turnover"],
        "test_unique_actions": r["test"]["unique_actions"],
    })

summary = pd.DataFrame(summary_rows)
print("\n=== SUMMARY (profit + risk metrics) ===")
display(summary)
