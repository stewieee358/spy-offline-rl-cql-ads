"""Freeze reviewed final checkpoints, then evaluate once on the fixed holdout."""
import argparse
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import torch
from experiment import ROOT, METHODS, Learner, evaluation_data, evaluate, metrics, digest, REGIMES

LOCK = ROOT/"freeze.json"
OUT = ROOT/"test"


def freeze():
    if LOCK.exists() or OUT.exists():
        raise FileExistsError("Already frozen")
    files = ["holdout.py", "review_runs.py", ROOT/"training.csv", ROOT/"validation.csv"]
    for seed in range(3):
        folder = ROOT/"main"/str(seed)
        config = json.loads((folder/"config.json").read_text())
        assert config["steps"] == 2000 and config["methods"] == METHODS
        assert all(digest(p) == h for p,h in config["hashes"].items())
        files.extend([folder/"config.json", *config["hashes"], *[folder/f"{m}.pt" for m in METHODS]])
    lock = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), start="2023", end="2025",
                selection="All seeds, final common step 2000, no validation winner selection",
                reference="Buy and hold from first next open, same entry cost, no exit",
                sha256={str(p):digest(p) for p in files})
    LOCK.write_text(json.dumps(lock,indent=2))


def test():
    lock = json.loads(LOCK.read_text())
    assert all(digest(p)==h for p,h in lock["sha256"].items())
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    data = evaluation_data(lock["start"],lock["end"])
    dec = data[0]
    assert dec.execution.max().year == 2025 and dec.index.min().year == 2023
    assert dec.execution.gt(dec.index).all()
    coverage = []
    for i, name in enumerate(REGIMES):
        active = dec.regime == i
        lengths = active.groupby(active.ne(active.shift()).cumsum()).sum()
        coverage.append(dict(regime=name, dates=active.sum(), runs=(lengths>0).sum(),
                             longest=lengths.max()))
    pd.DataFrame(coverage).to_csv(OUT/"coverage.csv", index=False)
    print(coverage)
    rows = []

    def record(method, seed, net):
        daily = evaluate(net, data)
        assert np.isfinite(daily.nav).all() and (daily.nav > 0).all()
        if net is None:
            np.testing.assert_allclose(daily.nav, 0.999 * np.cumprod(dec.night*dec.day)/dec.night.iloc[0])
        daily.to_csv(OUT/f"{method}_{seed}.csv", index=False)
        rows.append(dict(method=method,seed=seed,**metrics(daily)))

    record("Hold","reference",None)
    for seed in range(3):
        for method, bonus in METHODS.items():
            agent = Learner(6,seed,bonus)
            agent.net.load_state_dict(torch.load(ROOT/"main"/str(seed)/f"{method}.pt", weights_only=True))
            record(method,seed,agent.net.eval())
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"scores.csv",index=False)
    means = results.drop(columns="seed").groupby("method",sort=False).mean()
    means.to_csv(OUT/"means.csv")
    print(results.round(6).to_string(index=False))
    print(means.round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze","test"])
    freeze() if parser.parse_args().mode == "freeze" else test()
