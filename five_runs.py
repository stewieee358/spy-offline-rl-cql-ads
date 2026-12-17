"""Train Task A's CQL-only cells on fixed original or redesigned data."""
import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiment import ROOT as BINARY, METHODS, SCALE, metrics
from src.market import digest
from src.five import FILE, GRID, ROOT, TASK_A_DATA, TASK_A_FILE, market, simulate
from src.learning import Batch, Learner, schedule
from synthetic import save_curves

TASK_ROOT = Path("artifacts/tasks")
CASES = {
    "A/A1": {"cell": "A1", "behavior_set": "original", "cql_weight": 0.1},
    "A/A2": {"cell": "A2", "behavior_set": "redesigned", "cql_weight": 1.0},
    "A/A3": {"cell": "A3", "behavior_set": "redesigned", "cql_weight": 0.1},
}


class FiveLearner(Learner):
    """Five-output CQL learner using the shared update implementation."""
    def __init__(self, seed, cql_weight=1.0):
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, len(GRID)),
        )
        self.target = deepcopy(self.net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.0003)
        self.bonus = None
        self.cql_weight = float(cql_weight)
        self.steps = 0


def pool(behavior_set):
    if behavior_set == "original":
        source, audit_path = FILE, ROOT / "audit.json"
    elif behavior_set == "redesigned":
        source, audit_path = TASK_A_FILE, TASK_A_DATA / "audit.json"
    else:
        raise ValueError(f"Unknown behavior set: {behavior_set}")

    audit = json.loads(audit_path.read_text())
    if digest(source) != audit["sha256"]:
        raise ValueError(f"Offline data does not match its audit: {source}")
    with np.load(source) as data_file:
        n = len(data_file["date"]) // 20 * 20
        block_count = n // 20
        fields = [
            torch.from_numpy(data_file[key][:n]).unflatten(0, (-1, 20))
            for key in Batch.__annotations__
        ]
    fields[2] *= SCALE
    return fields, block_count, source


def evaluate(agent, data):
    return simulate(data, lambda state: int(agent.action(torch.from_numpy(state))))


def summary(daily):
    row = metrics(daily)
    row["turnover"] = row.pop("switches")
    row["annual_turnover"] = row["turnover"] * 252 / len(daily)
    row["target_changes"] = int(
        daily.action.diff().fillna(daily.action.iloc[0]).ne(0).sum()
    )
    for i, weight in enumerate(GRID):
        row[f"days_{i * 25}"] = int((daily.action == weight).sum())
    return row


def train(seed):
    case = os.environ.get("SPY_CASE")
    if case not in CASES:
        allowed = ", ".join(CASES)
        raise ValueError(f"Set SPY_CASE to one of: {allowed}")
    settings = CASES[case]
    cell, behavior_set, cql_weight = (
        settings["cell"], settings["behavior_set"], settings["cql_weight"]
    )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    template = ROOT / "main" / str(seed)
    config = json.loads((template / "config.json").read_text())
    if config["steps"] != 2000 or config["methods"] != METHODS:
        raise ValueError("Five-action seed config does not match the reference settings")
    if config["reward_scale"] != SCALE:
        raise ValueError("Five-action reward scale differs from the reference")

    output_root = TASK_ROOT / case
    folder = output_root / "main" / str(seed)
    folder.mkdir(parents=True, exist_ok=False)

    data, block_count, source = pool(behavior_set)
    draws = schedule(block_count, config["steps"], seed)
    reference_draws = np.load(BINARY / "main" / str(seed) / "draws.npy")
    np.testing.assert_array_equal(draws.numpy(), reference_draws)
    np.save(folder / "draws.npy", draws.numpy())

    # Keep the original five-action manifest as provenance and separately hash
    # the actual Task A inputs, code and saved sampling schedule.
    reference_hashes = dict(config.get("hashes", {}))
    config.update(
        case=case, cell=cell, behavior_set=behavior_set,
        methods={"CQL": None}, cql_weight=float(cql_weight),
        architecture=[6, 64, 64, 5], targets=GRID.tolist(), exploratory=True,
        steps=2000, cost=config.get("cost", 0.001),
        data_file=str(source), data_sha256=digest(source),
        audit_file=str(TASK_A_DATA / "audit.json") if behavior_set == "redesigned" else str(ROOT / "audit.json"),
        draw_source=str(folder / "draws.npy"), reference_hashes=reference_hashes,
        hashes={}, torch=torch.__version__,
    )
    hashed_paths = [
        "src/market.py", "src/learning.py", "src/five.py",
        "five_runs.py", "experiment.py", "data/SPY.csv",
        "data/scaler.json", str(source), str(folder / "draws.npy"),
    ]
    config["hashes"] = {path: digest(path) for path in hashed_paths}
    (folder / "config.json").write_text(json.dumps(config, indent=2))

    validation = market("2019", "2022")
    agent = FiveLearner(seed, cql_weight=cql_weight)
    rows, checkpoints = [], []
    started = time.perf_counter()
    for ids in draws:
        row = agent.step(Batch(*(field[ids] for field in data)))
        row["penalty"] = row["cql_penalty_weighted"]
        row["penalty_raw"] = row["cql_penalty_raw"]
        row["penalty_weighted"] = row["cql_penalty_weighted"]
        rows.append(row)
        if agent.steps % 500 == 0:
            daily = evaluate(agent, validation)
            daily.to_csv(folder / f"CQL_validation_step_{agent.steps}.csv", index=False)
            checkpoints.append(
                dict(method="CQL", cell=cell, cql_weight=cql_weight, seed=seed,
                     step=agent.steps, **summary(daily),
                     seconds=time.perf_counter() - started)
            )

    pd.DataFrame(rows).to_csv(folder / "CQL.csv", index=False)
    torch.save(agent.net.state_dict(), folder / "CQL.pt")
    daily.to_csv(folder / "CQL_validation.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(folder / "validation.csv", index=False)
    save_curves({"CQL": rows}, folder, f"Task A {cell} | seed {seed} | training")
    print(cell, seed, checkpoints[-1]["sharpe"], checkpoints[-1]["exposure"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    train(args.seed)
