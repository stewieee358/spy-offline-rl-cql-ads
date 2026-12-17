"""Freeze and score one Task A CQL cell against the reused A0 baseline."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment import ROOT as BINARY
from five_runs import CASES, ROOT, TASK_ROOT, FiveLearner, evaluate, summary
from src.market import digest
from src.five import market, simulate


BASELINE_ROOT = ROOT


def task_case():
    case = os.environ.get("SPY_CASE")
    if case not in CASES:
        allowed = ", ".join(CASES)
        raise ValueError(f"Set SPY_CASE to one of: {allowed}")
    return case, CASES[case], TASK_ROOT / case


def check_original():
    """Verify the fixed original manifest, normalizing its Windows paths."""
    manifest = json.loads((BASELINE_ROOT / "binary_before.json").read_text())
    mismatches = [
        path for path, expected in manifest.items()
        if digest(Path(path.replace(chr(92), "/"))) != expected
    ]
    if mismatches:
        raise ValueError(f"Original integrity manifest mismatch: {mismatches[:5]}")


def _load_agent(seed, cql_weight, checkpoint):
    agent = FiveLearner(seed, cql_weight=cql_weight)
    agent.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return agent


def _verify_replay(agent, validation_data, checkpoint_csv):
    replay = evaluate(agent, validation_data)
    recorded = pd.read_csv(checkpoint_csv)
    np.testing.assert_array_equal(replay.action, recorded.action)
    np.testing.assert_allclose(replay.nav, recorded.nav, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(replay.net, recorded.net, rtol=1e-12, atol=1e-12)
    return replay


def freeze():
    check_original()
    case, settings, case_root = task_case()
    lock_path, out_path = case_root / "freeze.json", case_root / "test"
    if lock_path.exists() or out_path.exists():
        raise FileExistsError("Task A freeze or test output already exists; refusing to overwrite")

    validation_data = market("2019", "2022")
    files = ["five_evaluate.py", BASELINE_ROOT / "binary_before.json", BASELINE_ROOT / "audit.json"]
    validation_tables, diagnostics = [], []
    expected_weight = float(settings["cql_weight"])

    for seed in range(3):
        baseline = BASELINE_ROOT / "main" / str(seed)
        folder = case_root / "main" / str(seed)
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text())
        if config.get("cell") != settings["cell"] or config.get("case") != case:
            raise ValueError(f"Wrong experiment cell in {config_path}")
        if config.get("methods") != {"CQL": None} or float(config.get("cql_weight", -1)) != expected_weight:
            raise ValueError(f"Wrong CQL settings in {config_path}")
        if config.get("behavior_set") != settings["behavior_set"] or config.get("steps") != 2000:
            raise ValueError(f"Wrong data or training length in {config_path}")
        if not all(digest(path) == expected for path, expected in config["hashes"].items()):
            raise ValueError(f"Task A input hashes do not match in {config_path}")
        if digest(config["data_file"]) != config["data_sha256"]:
            raise ValueError(f"Offline data digest does not match in {config_path}")

        draws = np.load(folder / "draws.npy")
        reference_draws = np.load(BINARY / "main" / str(seed) / "draws.npy")
        np.testing.assert_array_equal(draws, reference_draws)
        if len(draws) != 2000:
            raise ValueError(f"Expected 2,000 training draws for seed {seed}")

        current_agent = _load_agent(seed, expected_weight, folder / "CQL.pt")
        replay = _verify_replay(current_agent, validation_data, folder / "CQL_validation.csv")
        log = pd.read_csv(folder / "CQL.csv")
        if len(log) != 2000 or not np.isfinite(log.select_dtypes(include=[np.number]).to_numpy()).all():
            raise ValueError(f"Invalid training log for {case}, seed {seed}")
        if not np.array_equal(log.step.to_numpy(), np.arange(1, 2001)):
            raise ValueError(f"Training steps are incomplete for {case}, seed {seed}")
        np.testing.assert_allclose(log.penalty, log.cql - log.td_mse, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(log.penalty_raw * expected_weight, log.penalty_weighted,
                                   rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(log.penalty, log.penalty_weighted, rtol=1e-6, atol=1e-7)

        baseline_agent = _load_agent(seed, 1.0, baseline / "CQL.pt")
        _verify_replay(baseline_agent, validation_data, baseline / "CQL_validation.csv")
        baseline_log = pd.read_csv(baseline / "CQL.csv")
        if len(baseline_log) != 2000:
            raise ValueError(f"A0 baseline log is incomplete for seed {seed}")

        baseline_validation = pd.read_csv(baseline / "validation.csv")
        baseline_validation = baseline_validation.loc[baseline_validation.method == "CQL"].copy()
        cell_validation = pd.read_csv(folder / "validation.csv")
        if set(cell_validation.method) != {"CQL"} or set(cell_validation.step) != {500, 1000, 1500, 2000}:
            raise ValueError(f"Unexpected validation checkpoints for {case}, seed {seed}")
        baseline_validation["cell"] = "A0"
        cell_validation["cell"] = settings["cell"]
        validation_tables.extend([baseline_validation, cell_validation])

        for label, run_folder in (("A0", baseline), (settings["cell"], folder)):
            files.extend([
                run_folder / "config.json", run_folder / "CQL.pt", run_folder / "CQL.csv",
                run_folder / "CQL_validation.csv",
            ])
            draws_path = (BINARY / "main" / str(seed) / "draws.npy"
                          if label == "A0" else run_folder / "draws.npy")
            files.append(draws_path)
        files.extend(folder / f"CQL_validation_step_{step}.csv" for step in (500, 1000, 1500, 2000))
        files.extend(config["hashes"].keys())
        diagnostics.extend([
            dict(cell="A0", method="CQL", seed=seed,
                 td_mse=baseline_log.td_mse.mean(), penalty=baseline_log.penalty.mean(),
                 initial_objective=baseline_log.cql[:500].mean(), final_objective=baseline_log.cql[1500:].mean()),
            dict(cell=settings["cell"], method="CQL", seed=seed,
                 td_mse=log.td_mse.mean(), penalty_raw=log.penalty_raw.mean(),
                 penalty_weighted=log.penalty_weighted.mean(), penalty=log.penalty.mean(),
                 initial_objective=log.cql[:500].mean(), final_objective=log.cql[1500:].mean()),
        ])

    training_table = pd.DataFrame(diagnostics)
    training_table.to_csv(case_root / "training.csv", index=False)
    validation_table = pd.concat(validation_tables, ignore_index=True)
    validation_table.to_csv(case_root / "validation.csv", index=False)
    unique_files = list(dict.fromkeys(str(path) for path in files))
    lock = dict(
        utc=datetime.now(timezone.utc).isoformat(), case=case,
        cell=settings["cell"], behavior_set=settings["behavior_set"],
        cql_weight=expected_weight, methods={"CQL": None}, seeds=[0, 1, 2],
        validation_period=[2019, 2022],
        hashes={path: digest(path) for path in unique_files},
        outputs={str(case_root / "training.csv"): digest(case_root / "training.csv"),
                 str(case_root / "validation.csv"): digest(case_root / "validation.csv")},
    )
    lock_path.write_text(json.dumps(lock, indent=2))
    print(training_table.round(5).to_string(index=False))
    print(validation_table.groupby(["cell", "step"])[["sharpe", "exposure", "turnover"]].mean())


def score():
    check_original()
    case, settings, case_root = task_case()
    lock_path, out_path = case_root / "freeze.json", case_root / "test"
    if not lock_path.exists():
        raise FileNotFoundError(f"Freeze the selected models first: {lock_path}")
    lock = json.loads(lock_path.read_text())
    if lock.get("case") != case or lock.get("cell") != settings["cell"]:
        raise ValueError("Freeze record belongs to a different Task A cell")
    if not all(digest(path) == expected for path, expected in lock["hashes"].items()):
        raise ValueError("Frozen inputs or checkpoints changed after freeze")
    if not all(digest(path) == expected for path, expected in lock["outputs"].items()):
        raise ValueError("Frozen training summaries changed after freeze")
    test_data = market("2023", "2025")
    hold = simulate(test_data, lambda obs: 4)
    cash = simulate(test_data, lambda obs: 0)
    reference_hold = pd.read_csv(BINARY / "test" / "Hold_reference.csv")
    hold_dates = pd.to_datetime(hold.decision).to_numpy(dtype="datetime64[D]")
    reference_dates = pd.to_datetime(reference_hold.decision).to_numpy(dtype="datetime64[D]")
    np.testing.assert_array_equal(hold_dates, reference_dates)
    np.testing.assert_allclose(hold.nav, reference_hold.nav, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(cash.net, 0.0, rtol=0, atol=1e-14)
    out_path.mkdir(parents=True, exist_ok=False)
    hold.to_csv(out_path / "Hold_reference.csv", index=False)
    cash.to_csv(out_path / "Cash_reference.csv", index=False)

    rows = [
        dict(cell="reference", method="Cash", seed="", **summary(cash)),
        dict(cell="reference", method="Buy-and-Hold", seed="", **summary(hold)),
    ]
    for seed in range(3):
        baseline = BASELINE_ROOT / "main" / str(seed)
        folder = case_root / "main" / str(seed)
        for cell, run_folder, weight in (
            ("A0", baseline, 1.0),
            (settings["cell"], folder, float(settings["cql_weight"])),
        ):
            agent = _load_agent(seed, weight, run_folder / "CQL.pt")
            daily = evaluate(agent, test_data)
            daily.to_csv(out_path / f"{cell}_CQL_{seed}.csv", index=False)
            rows.append(dict(cell=cell, method="CQL", seed=seed, **summary(daily)))
    table = pd.DataFrame(rows)
    table.to_csv(out_path / "scores.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "score"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    freeze() if args.mode == "freeze" else score()
