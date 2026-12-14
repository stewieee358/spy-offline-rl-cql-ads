"""Freeze and score a prespecified exploratory rerun on the previously seen dates."""
import argparse
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch

from five_runs import BINARY, METHODS, ROOT, FiveLearner, evaluate, summary
from src.market import digest
from src.five import market, simulate

LOCK = ROOT/"freeze.json"
OUT = ROOT/"test"


def check_original():
    manifest = json.loads((ROOT/"binary_before.json").read_text())
    assert all(digest(p)==h for p,h in manifest.items())


def freeze():
    check_original()
    assert not LOCK.exists() and not OUT.exists()
    files = ["five_evaluate.py", ROOT/"audit.json"]
    validation, diagnostics = [], []
    val = market("2019","2022")
    for seed in range(3):
        folder = ROOT/"main"/str(seed)
        config = json.loads((folder/"config.json").read_text())
        assert all(digest(p)==v for p,v in config["hashes"].items())
        files.extend([folder/"config.json",*config["hashes"]])
        validation.append(pd.read_csv(folder/"validation.csv"))
        for method,bonus in METHODS.items():
            path = folder/f"{method}.pt"
            files.append(path)
            agent = FiveLearner(seed,bonus)
            agent.net.load_state_dict(torch.load(path, weights_only=True))
            replay = evaluate(agent,val)
            recorded = pd.read_csv(folder/f"{method}_validation.csv")
            np.testing.assert_allclose(replay.nav,recorded.nav)
            np.testing.assert_array_equal(replay.action,recorded.action)
            log = pd.read_csv(folder/f"{method}.csv")
            assert len(log)==2000 and np.isfinite(log.values).all()
            entry = dict(seed=seed, method=method, mse=log.td_mse.mean(),
                         penalty=log.penalty.mean(), initial=log.cql[:500].mean(),
                         previous=log.cql[1000:1500].mean(), final=log.cql[1500:].mean())
            if bonus is not None:
                assert (log.js_gain*bonus+1e-6 >= log.error_gap).all()
                entry.update(changed=(log.block!=log.error_winner).sum(),js=log.js.mean(),
                             error_range=log.error_span.mean(),js_range=log.js_span.mean())
            diagnostics.append(entry)
    table = pd.DataFrame(diagnostics)
    table.to_csv(ROOT/"training.csv",index=False)
    results = pd.concat(validation)
    results.to_csv(ROOT/"validation.csv",index=False)
    print(table.round(4).to_string(index=False))
    print(results.groupby(["method","step"])[["sharpe","exposure","turnover"]].mean())
    LOCK.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                    scope="Exploratory sensitivity using previously observed SPY 2023-2025",
                    selection="All three final seeds at 2000 updates, no tuning",
                    hashes={str(p):digest(p) for p in files}),indent=2))


def score():
    check_original()
    assert all(digest(p)==v for p,v in json.loads(LOCK.read_text())["hashes"].items())
    OUT.mkdir(exist_ok=False)
    data = market("2023","2025")
    hold = simulate(data,lambda obs:4)
    ref = pd.read_csv(BINARY/"test"/"Hold_reference.csv")
    np.testing.assert_allclose(hold.nav,ref.nav,rtol=1e-11)
    rows = []
    for seed in range(3):
        for name,bonus in METHODS.items():
            agent = FiveLearner(seed,bonus)
            agent.net.load_state_dict(torch.load(ROOT/"main"/str(seed)/f"{name}.pt",weights_only=True))
            df = evaluate(agent,data)
            df.to_csv(OUT/f"{name}_{seed}.csv",index=False)
            rows.append(dict(seed=seed,method=name,**summary(df)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"scores.csv",index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze","score"])
    torch.set_num_threads(1)
    freeze() if parser.parse_args().mode=="freeze" else score()
