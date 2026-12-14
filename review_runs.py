"""Summarize training and validation before deciding whether to freeze."""
import json
import numpy as np
import pandas as pd
from experiment import ROOT, METHODS, digest, schedule

if __name__ == "__main__":
    summaries, checks, windows = [], [], []
    for seed in range(3):
        folder = ROOT/"main"/str(seed)
        config = json.loads((folder/"config.json").read_text())
        assert all(digest(p) == h for p,h in config["hashes"].items())
        draws = np.load(folder/"draws.npy")
        np.testing.assert_array_equal(draws, schedule(173, 2000, seed).numpy())
        validation = pd.read_csv(folder/"validation.csv")
        checks.append(validation.assign(seed=seed))
        for method, bonus in METHODS.items():
            d = pd.read_csv(folder/f"{method}.csv")
            assert len(d)==2000 and np.isfinite(d.values).all()
            summary = dict(seed=seed, method=method, mse=d.td_mse.mean(),
                           penalty=d.penalty.mean(), initial=d.cql[:500].mean(),
                           previous=d.cql[1000:1500].mean(), final=d.cql[-500:].mean())
            if bonus is not None:
                np.testing.assert_array_equal(draws[np.arange(len(d)),d.block], d.held_block)
                assert (d.js_gain*bonus+1e-6 >= d.error_gap).all()
                changed = d.block != d.error_winner
                summary.update(changed=changed.sum(), error=d.norm_error.mean(), js=d.js.mean(),
                               error_range=d.error_span.mean(), js_range=d.js_span.mean(),
                               gap_if_changed=d.error_gap[changed].mean(), gain_if_changed=d.js_gain[changed].mean())
            summaries.append(summary)
            frame = d.groupby((d.step-1)//100)[["objective","td_mse","penalty","cql"]].mean()
            windows.append(frame.assign(seed=seed, method=method, end=(frame.index+1)*100))
    for file, frame in [("training",pd.DataFrame(summaries)), ("validation",pd.concat(checks)),
                        ("windows",pd.concat(windows))]:
        frame.to_csv(ROOT/f"{file}.csv", index=False)
    print(pd.DataFrame(summaries).round(5).to_string(index=False))
    print(pd.concat(checks).pivot(index=["method","seed"],columns="step",
                                  values=["sharpe","exposure","switches"]).round(3))
