"""Train on the fixed SPY pool. This entry point evaluates validation only."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.learning import Batch, Learner, schedule
from src.market import COST, DATA, REGIMES, digest, features, period, simulate, snapshot
from synthetic import save_curves

ROOT = Path("artifacts/spy")
METHODS = {"CQL": None, "ADS": 0., "Regime_ADS": 1.}
SCALE = 100.


def pool():
    path = DATA / "offline.npz"
    assert digest(path) == json.loads((DATA / "audit.json").read_text())["dataset_sha256"]
    fields = []
    with np.load(path) as data:
        size = len(data["date"]) // 20 * 20
        for name in Batch.__annotations__:
            x = torch.from_numpy(data[name][:size]).unflatten(0, (-1, 20))
            fields.append(x * SCALE if name == "reward" else x)
    return fields


def evaluation_data(start, end):
    scaler = json.loads((DATA / "scaler.json").read_text())
    dec, states = period(features(snapshot().loc[:end]), start, end, scaler)
    # Both hypothetical actions depend on the current position and close features only.
    inputs = np.concatenate([np.repeat(states[:-1,None], 2, axis=1),
                             np.broadcast_to(np.array([0, 1])[None,:,None], (len(dec), 2, 1))], axis=2)
    return dec, torch.tensor(inputs, dtype=torch.float32)


@torch.no_grad()
def evaluate(net, evaluation):
    dec, inputs = evaluation
    choices = (np.ones((len(dec), 2), int) if net is None else
               net(inputs).argmax(-1).numpy())
    return simulate(dec, choices)


def metrics(df):
    r = df.net
    peak = df.nav.cummax().clip(lower=1)
    result = dict(annual=df.nav.iloc[-1]**(252/len(r))-1,
                  sharpe=r.mean()*np.sqrt(252)/r.std() if r.std() > 0 else np.nan,
                  drawdown=(1-df.nav/peak).max(), exposure=df.action.mean(),
                  switches=df.turnover.sum(), total=df.nav.iloc[-1]-1)
    result.update({label: r[df.regime == label].mean() for label in REGIMES})
    return result


def train(stage, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    steps = 100 if stage == "pilot" else 2000
    folder = ROOT / stage / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    validation = evaluation_data("2019", "2022")
    data = pool()
    draws = schedule(len(data[0]), steps, seed)
    np.save(folder/"draws.npy", draws.numpy())
    config = dict(seed=seed, steps=steps, methods=METHODS, reward_scale=SCALE, cost=COST,
                  inner_lr=.001, lr=.0003, gamma=.99, target_interval=100, cql_weight=1,
                  architecture=[6,64,64,2], optimizer="Adam", sample=[5,20,4],
                  device="cpu", threads=1, torch=torch.__version__, python=platform.python_version(),
                  numpy=np.__version__, pandas=pd.__version__, validation=[2019,2022],
                  hashes={p:digest(p) for p in ["src/market.py","src/learning.py","experiment.py",
                          "data/SPY.csv","data/offline.npz","data/scaler.json",str(folder/"draws.npy")]})
    (folder/"config.json").write_text(json.dumps(config, indent=2))
    histories, checks = {}, []
    for method, bonus in METHODS.items():
        start = time.perf_counter()
        agent = Learner(6, seed, bonus)
        rows = []
        for ids in draws:
            row = agent.step(Batch(*(x[ids] for x in data)))
            row["penalty"] = row["cql"] - row["td_mse"]
            if bonus is not None:
                row["held_block"] = int(ids[row["block"]])
            rows.append(row)
            if agent.steps == steps or agent.steps % 500 == 0:
                daily = evaluate(agent.net, validation)
                checks.append(dict(method=method, step=agent.steps, **metrics(daily),
                                   seconds=time.perf_counter()-start))
        daily.to_csv(folder/f"{method}_validation.csv", index=False)
        torch.save(agent.net.state_dict(), folder/f"{method}.pt")
        histories[method] = rows
        print(stage, seed, method, checks[-1], flush=True)
    save_curves(histories, folder, f"SPY training | {stage}, seed {seed} | raw updates")
    pd.DataFrame(checks).to_csv(folder/"validation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot","main"])
    parser.add_argument("seed", type=int, choices=[0,1,2])
    args = parser.parse_args()
    train(args.stage, args.seed)
