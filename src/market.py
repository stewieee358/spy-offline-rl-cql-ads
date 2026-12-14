"""Close decisions, next-open execution, close-to-close accounting."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

DATA = Path("data")
FEATURES = ["r1", "r5", "r20", "r60", "vol20"]
REGIMES = ["bear", "sideways", "bull"]
COST = 0.001


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot():
    path = DATA / "SPY.csv"
    if digest(path) != json.loads((DATA / "snapshot.json").read_text())["sha256"]:
        raise ValueError("SPY snapshot changed")
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def audit(p, sessions):
    if not p.index.equals(sessions):
        raise ValueError(f"Check ordering, duplicates and session differences: {p.index.symmetric_difference(sessions)}")
    prices = p[["Open", "High", "Low", "Close", "Volume"]]
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Invalid prices or volume")
    # Allow only sub-nanodollar roundoff from adjusted prices.
    if (p.High + 1e-9 < p[["Open", "Close"]].max(axis=1)).any() or (p.Low - 1e-9 > p[["Open", "Close"]].min(axis=1)).any():
        raise ValueError("Inconsistent OHLC")


def regimes(r):
    return np.select([r < -0.05, r > 0.05], [0, 2], default=1)


def features(prices):
    frame = prices[["Open", "Close"]].copy()
    for n in (1, 5, 20, 60):
        frame[f"r{n}"] = frame.Close.pct_change(n, fill_method=None)
    frame["vol20"] = frame.r1.rolling(20).std()
    frame = frame.iloc[60:].copy()
    frame["regime"] = regimes(frame.r60)
    return frame


def period(frame, start, end, scaler):
    """Slice before shifting to exclude cross-boundary transitions."""
    part = frame.loc[start:end].copy()
    for col in FEATURES:
        part["z_" + col] = (part[col] - scaler["mean"][col]) / scaler["std"][col]
    part["execution"] = part.index.to_series().shift(-1)
    part["night"] = part.Open.shift(-1) / part.Close
    part["day"] = (part.Close / part.Open).shift(-1)
    states = part[["z_" + col for col in FEATURES]].to_numpy()
    return part.iloc[:-1].copy(), states


def growth(old, action, night, day, cost=COST):
    if not np.isin(old, [0, 1]).all() or not np.isin(action, [0, 1]).all():
        raise ValueError("Binary positions required")
    return (1 + old * (night - 1)) * (1 - cost * np.abs(action - old)) * (1 + action * (day - 1))


def dataset(decisions, states, seed=42):
    n = len(decisions)
    actions = np.column_stack([np.zeros(n, int), np.ones(n, int),
                               (decisions.r20 > 0).astype(int),
                               np.random.default_rng(seed).integers(2, size=n)])
    old = np.vstack([np.zeros(4, int), actions[:-1]])
    gross = growth(old, actions, decisions.night.to_numpy()[:, None],
                   decisions.day.to_numpy()[:, None])

    def obs(x, positions):
        return np.concatenate([np.repeat(x[:, None], 4, axis=1), positions[..., None]], axis=2).astype("float32")

    return dict(state=obs(states[:-1], old), successor=obs(states[1:], actions),
                action=actions.astype("int64"), reward=np.log(gross).astype("float32"),
                terminal=np.zeros_like(actions, bool), timeout=np.arange(n)[:, None].repeat(4, 1) == n - 1,
                date=decisions.index.to_numpy(), execution=decisions.execution.to_numpy(),
                regime=decisions.regime.to_numpy(dtype="int64"), block=np.arange(n)//20,
                trajectory=np.array(["cash", "hold", "momentum", "random"]))


def simulate(decisions, choices):
    """choices[t, current position] is known at close t, before either return."""
    old = np.zeros(len(decisions), int)
    action = np.empty_like(old)
    for i in range(len(old)):
        if i:
            old[i] = action[i-1]
        action[i] = choices[i, old[i]]
    gross = growth(old, action, decisions.night.to_numpy(), decisions.day.to_numpy())
    return pd.DataFrame(dict(decision=decisions.index, execution=decisions.execution.to_numpy(),
                             regime=np.array(REGIMES)[decisions.regime], old=old, action=action,
                             turnover=np.abs(old-action), net=gross-1, nav=gross.cumprod()))


def build():
    import exchange_calendars as xc
    prices = snapshot()
    sessions = xc.get_calendar("XNYS", start="2005", end="2026").sessions
    audit(prices, sessions)
    frame = features(prices.loc[:"2022"])
    train = frame.loc[:"2018", FEATURES]
    scaler = train.agg(["mean", "std"]).T.to_dict()
    (DATA / "scaler.json").write_text(json.dumps(scaler, indent=2))
    dec, states = period(frame, "2005", "2018", scaler)
    arrays = dataset(dec, states)
    np.savez_compressed(DATA / "offline.npz", **arrays)
    info = dict(calendar="XNYS", calendar_version=xc.__version__, sessions=len(sessions),
                dividend_dates=int((prices.Dividends != 0).sum()), splits=int((prices["Stock Splits"] != 0).sum()),
                train_start=str(dec.index[0].date()), last_reward=str(dec.execution.iloc[-1].date()),
                train_dates=len(dec), transitions=arrays["reward"].size, complete_blocks=len(dec)//20,
                omitted_tail_dates=len(dec)%20, random_seed=42, cost=COST,
                validation_dates=len(period(frame, "2019", "2022", scaler)[0]),
                train_regime_dates=dec.regime.value_counts().to_dict(),
                position_action_counts=pd.crosstab(arrays["state"][..., -1].flatten().astype(int),
                                                    arrays["action"].flatten()).to_numpy().tolist(),
                reward_std=float(arrays["reward"].std()), dataset_sha256=digest(DATA / "offline.npz"))
    (DATA / "audit.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    build()
