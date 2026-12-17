"""Exploratory five-target extension of the frozen binary environment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.market import COST, DATA, REGIMES, digest, features, period, snapshot

ROOT = Path("artifacts/five")
GRID = np.arange(5)/4
FILE = DATA/"offline_five.npz"
TASK_A_ROOT = Path("artifacts/tasks/A")
TASK_A_DATA = TASK_A_ROOT / "data"
TASK_A_FILE = TASK_A_DATA / "offline_five.npz"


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


def _bin_ids(values, thresholds):
    values = np.asarray(values, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    return (values[:, None] >= thresholds[None, :]).sum(axis=1).astype("int64")


def dataset(dec, states, behavior_set="original"):
    n = len(dec)
    random_ids = np.random.default_rng(42).integers(0, 5, size=n)

    if behavior_set == "original":
        ids = np.column_stack([
            np.zeros(n, dtype=int),
            np.full(n, 4, dtype=int),
            4 * (dec["r20"].to_numpy() > 0).astype(int),
            random_ids,
        ])
        trajectories = np.array(["cash", "hold", "momentum", "random"])

    elif behavior_set == "redesigned":
        momentum = _bin_ids(
            dec["r20"].to_numpy(), [-0.04, -0.01, 0.01, 0.04]
        )
        mean_reversion = 4 - _bin_ids(
            dec["r5"].to_numpy(), [-0.02, -0.005, 0.005, 0.02]
        )
        volatility = 4 - _bin_ids(
            dec["vol20"].to_numpy(), [0.006, 0.010, 0.015, 0.025]
        )
        ids = np.column_stack([
            momentum, mean_reversion, volatility, random_ids
        ])
        trajectories = np.array([
            "momentum", "mean_reversion", "volatility", "random"
        ])

    else:
        raise ValueError(f"Unknown behavior_set: {behavior_set}")

    ids = ids.astype("int64")
    weights = GRID[ids]
    day = dec.day.to_numpy()[:, None]
    old = np.vstack([np.zeros(4), close_weight(weights[:-1], day[:-1])])
    gross, pre, turnover, end = settle(
        old, weights, dec.night.to_numpy()[:, None], day
    )

    def obs(x, positions):
        return np.concatenate(
            [np.repeat(x[:, None], 4, axis=1), positions[..., None]],
            axis=2,
        ).astype("float32")

    return dict(
        state=obs(states[:-1], old),
        action=ids,
        reward=np.log(gross).astype("float32"),
        successor=obs(states[1:], end),
        terminal=np.zeros_like(ids, dtype=bool),
        timeout=np.arange(n)[:, None].repeat(4, axis=1) == n - 1,
        date=dec.index.to_numpy(),
        execution=dec.execution.to_numpy(),
        regime=dec.regime.to_numpy(dtype="int64"),
        block=np.arange(n) // 20,
        trajectory=trajectories,
        target=weights,
        pre=pre,
        turnover=turnover,
    )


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

def build_task_a():
    outputs = [
        TASK_A_FILE,
        TASK_A_DATA / "audit.json",
        TASK_A_DATA / "coverage.csv",
        TASK_A_DATA / "behavior_coverage.csv",
        TASK_A_DATA / "transitions.csv",
    ]
    # Reruns refresh only the Task A outputs listed above.

    TASK_A_DATA.mkdir(parents=True, exist_ok=True)
    x = dataset(*market("2005", "2018"), behavior_set="redesigned")

    # Confirm that the redesigned dataset uses the same dates,
    # regimes, blocks, execution schedule and market features.
    with np.load(FILE) as original:
        for key in ["block", "execution", "date", "regime", "timeout", "terminal"]:
            np.testing.assert_array_equal(x[key], original[key])

        for key in ["state", "successor"]:
            np.testing.assert_array_equal(x[key][..., :5], original[key][..., :5])

        # The seeded random trajectory must remain unchanged.
        np.testing.assert_array_equal(x["action"][:, 3], original["action"][:, 3])
        for key in ["state", "successor", "reward", "target", "pre", "turnover"]:
            np.testing.assert_allclose(
                x[key][:, 3], original[key][:, 3], rtol=1e-12, atol=1e-12,
                err_msg=f"Random trajectory mismatch in {key}",
            )

    assert x["action"].shape == (3462, 4)
    assert x["action"].size == 13848
    assert np.isfinite(x["reward"]).all()
    assert np.isin(x["action"], np.arange(5)).all()

    eligible_dates = len(x["date"]) // 20 * 20
    eligible_actions = x["action"][:eligible_dates]

    # Action counts by market regime, pooling the four trajectories.
    by_regime = pd.crosstab(
        np.repeat(x["regime"][:eligible_dates], 4),
        eligible_actions.flatten(),
    )
    by_regime = by_regime.reindex(
        index=range(3), columns=range(5), fill_value=0
    )
    by_regime.index = REGIMES
    by_regime.columns = GRID
    by_regime.to_csv(TASK_A_DATA / "coverage.csv")

    # Action counts by trajectory.
    by_behavior = pd.DataFrame(
        {
            name: np.bincount(eligible_actions[:, j], minlength=5)
            for j, name in enumerate(x["trajectory"])
        },
        index=GRID,
    )
    by_behavior.index.name = "target"
    by_behavior.to_csv(TASK_A_DATA / "behavior_coverage.csv")

    # Count consecutive actions within each trajectory only.
    transition_counts = np.zeros((5, 5), dtype=np.int64)
    for j in range(eligible_actions.shape[1]):
        previous = eligible_actions[:-1, j]
        following = eligible_actions[1:, j]
        np.add.at(transition_counts, (previous, following), 1)

    transitions = pd.DataFrame(
        transition_counts, index=GRID, columns=GRID
    )
    transitions.index.name = "from_target"
    transitions.columns.name = "to_target"
    transitions.to_csv(TASK_A_DATA / "transitions.csv")

    np.savez_compressed(TASK_A_FILE, **x)

    audit_info = dict(
        behavior_set="redesigned",
        trajectories=x["trajectory"].tolist(),
        full_rows=int(x["action"].size),
        sampled_pool_rows=int(eligible_actions.size),
        decisions=int(len(x["date"])),
        complete_blocks=int(eligible_dates // 20),
        omitted_tail_dates=int(len(x["date"]) - eligible_dates),
        counts=np.bincount(eligible_actions.flatten(), minlength=5).tolist(),
        counts_by_trajectory={
            name: np.bincount(eligible_actions[:, j], minlength=5).tolist()
            for j, name in enumerate(x["trajectory"])
        },
        targets=GRID.tolist(),
        random_seed=42,
        cost=COST,
        reward_sd=float(x["reward"][:eligible_dates].std()),
        source_original_sha256=digest(FILE),
        sha256=digest(TASK_A_FILE),
    )
    (TASK_A_DATA / "audit.json").write_text(
        json.dumps(audit_info, indent=2)
    )
    print(audit_info)
    print("Coverage by regime:")
    print(by_regime)
    print("Within-trajectory transitions:")
    print(transitions)

if __name__ == "__main__":
    build()
