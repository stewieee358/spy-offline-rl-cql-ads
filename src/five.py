"""Exploratory five-target extension of the frozen binary environment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.market import COST, DATA, REGIMES, digest, features, period, snapshot

ROOT = Path("artifacts/five")
GRID = np.arange(5)/4
FILE = DATA/"offline_five.npz"


def market(start, end):
    scaler = json.loads((DATA/"scaler.json").read_text())
    return period(features(snapshot().loc[:end]), start, end, scaler)


def close_weight(w, day):
    return w*day / (1-w + w*day)


def settle(old, w, night, day, cost=COST):
    """Existing exposure drifts before trading. Fee is a fraction of pre-fill NAV."""
    if not (np.isin(w, GRID).all() and np.all((old >= 0) & (old <= 1))):
        raise ValueError("Invalid target or exposure")
    overnight = 1-old + old*night
    pre = old*night / overnight
    turnover = np.abs(w-pre)
    gross = overnight * (1-cost*turnover) * (1-w+w*day)
    return gross, pre, turnover, close_weight(w, day)


def dataset(dec, states):
    # Preserve all three deterministic behaviors. Only the random arm changes.
    n = len(dec)
    ids = np.column_stack([np.zeros(n,int), np.full(n,4),
                           4*(dec.r20 > 0).astype(int),
                           np.random.default_rng(42).integers(5, size=n)]).astype("int64")
    weights = GRID[ids]
    day = dec.day.to_numpy()[:,None]
    old = np.vstack([np.zeros(4), close_weight(weights[:-1], day[:-1])])
    gross, pre, turnover, end = settle(old, weights, dec.night.to_numpy()[:,None], day)

    def obs(x, positions):
        return np.concatenate([np.repeat(x[:,None],4,axis=1),positions[...,None]],axis=2).astype("float32")

    return dict(state=obs(states[:-1],old), action=ids, reward=np.log(gross).astype("float32"),
                successor=obs(states[1:],end), terminal=np.zeros_like(ids,bool),
                timeout=np.arange(n)[:,None].repeat(4,1)==n-1, date=dec.index.to_numpy(),
                execution=dec.execution.to_numpy(), regime=dec.regime.to_numpy(dtype="int64"),
                block=np.arange(n)//20, trajectory=np.array(["cash","hold","momentum","random"]),
                target=weights, pre=pre, turnover=turnover)


def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    x = dataset(*market("2005","2018"))
    with np.load(DATA/"offline.npz") as original:
        for key in ["block","execution","date","regime","timeout","terminal"]:
            np.testing.assert_array_equal(x[key],original[key])
        for key in ["state","successor","reward"]:
            np.testing.assert_array_equal(x[key][:,:3],original[key][:,:3])
    n = len(x["date"])//20*20
    action = x["action"][:n]
    by_regime = pd.crosstab(np.repeat(x["regime"][:n],4),action.flatten())
    by_regime.index = REGIMES
    by_regime.columns = GRID
    by_regime.to_csv(ROOT/"coverage.csv")
    pairs = pd.crosstab(action[:-1].flatten(),action[1:].flatten())
    assert pairs.shape == (5,5) and pairs.min().min() > 0 and by_regime.min().min() > 0
    pairs.index = pairs.columns = GRID
    pairs.to_csv(ROOT/"transitions.csv")
    np.savez_compressed(FILE,**x)
    audit = dict(full_rows=x["action"].size, sampled_pool_rows=action.size,
                 counts=np.bincount(action.flatten()).tolist(), targets=GRID.tolist(),
                 random_seed=42, reward_sd=float(x["reward"][:n].std()), sha256=digest(FILE))
    (ROOT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(audit, by_regime, pairs, sep="\n")


def simulate(data, choose):
    dec, states = data
    old = 0.
    rows = []
    for i,(night,day) in enumerate(zip(dec.night,dec.day)):
        idx = choose(np.append(states[i],old).astype("float32"))
        if not isinstance(idx,(int,np.integer)) or not 0 <= idx <= 4:
            raise ValueError("Expected action ID 0 through 4")
        w = GRID[idx]
        gross, pre, turn, end = settle(old,w,night,day)
        rows.append((old,idx,w,pre,turn,end,gross-1))
        old = end
    result = pd.DataFrame(rows, columns=["old","id","action","pre","turnover","end","net"])
    result["decision"] = dec.index
    result["execution"] = dec.execution.to_numpy()
    result["regime"] = np.array(REGIMES)[dec.regime]
    result["nav"] = (1+result.net).cumprod()
    return result


if __name__ == "__main__":
    build()
