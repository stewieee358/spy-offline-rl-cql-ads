"""Exploratory five-action runs. Reuse frozen binary learning and sampling code."""
import argparse
from copy import deepcopy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn

from experiment import ROOT as BINARY, METHODS, SCALE, metrics
from src.market import digest
from src.five import FILE, GRID, ROOT, market, simulate
from src.learning import Batch, Learner, schedule
from synthetic import save_curves


class FiveLearner(Learner):
    """Same hidden initialization and optimizer. Inherit the complete update."""
    def __init__(self, seed, bonus):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(6,64), nn.ReLU(), nn.Linear(64,64),
                                 nn.ReLU(), nn.Linear(64,len(GRID)))
        self.target = deepcopy(self.net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.0003)
        self.bonus = bonus
        self.steps = 0


def pool():
    assert digest(FILE) == json.loads((ROOT/"audit.json").read_text())["sha256"]
    with np.load(FILE) as d:
        n = len(d["date"])//20*20
        fields = [torch.from_numpy(d[k][:n]).unflatten(0,(-1,20)) for k in Batch.__annotations__]
    fields[2] *= SCALE
    return fields


def evaluate(agent, data):
    return simulate(data, lambda state: int(agent.action(torch.from_numpy(state))))


def summary(daily):
    row = metrics(daily)
    row["turnover"] = row.pop("switches")
    row["annual_turnover"] = row["turnover"] * 252 / len(daily)
    row["target_changes"] = int(daily.action.diff().fillna(daily.action.iloc[0]).ne(0).sum())
    for i,w in enumerate(GRID):
        row[f"days_{i*25}"] = int((daily.action==w).sum())
    return row


def train(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = BINARY/"main"/str(seed)
    config = json.loads((base/"config.json").read_text())
    assert all(digest(p)==h for p,h in config["hashes"].items())
    assert config["steps"]==2000 and config["methods"]==METHODS and config["reward_scale"]==SCALE
    folder = ROOT/"main"/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    data = pool()
    draws = schedule(len(data[0]), config["steps"], seed)
    np.testing.assert_array_equal(draws, np.load(base/"draws.npy"))
    config["hashes"].pop("data/offline.npz")
    for p in [FILE, "five_runs.py","src/five.py", "synthetic.py"]:
        config["hashes"][str(p)] = digest(p)
    config.update(architecture=[6,64,64,5], targets=GRID.tolist(), exploratory=True,
                  draw_source=str(base/"draws.npy"),torch=torch.__version__)
    (folder/"config.json").write_text(json.dumps(config,indent=2))
    val = market("2019","2022")
    results, histories = [], {}
    for name, bonus in METHODS.items():
        start = time.perf_counter()
        agent = FiveLearner(seed,bonus)
        rows = []
        for ids in draws:
            row = agent.step(Batch(*(x[ids] for x in data)))
            row["penalty"] = row["cql"] - row["td_mse"]
            if bonus is not None:
                row["held_block"] = int(ids[row["block"]])
            rows.append(row)
            if agent.steps % 500 == 0:
                daily = evaluate(agent,val)
                results.append(dict(method=name,seed=seed,step=agent.steps,**summary(daily),
                                    seconds=time.perf_counter()-start))
        daily.to_csv(folder/f"{name}_validation.csv",index=False)
        torch.save(agent.net.state_dict(),folder/f"{name}.pt")
        histories[name] = rows
        print(seed,name,results[-1]["sharpe"],results[-1]["exposure"],flush=True)
    save_curves(histories,folder,f"Five discrete weights | seed {seed} | training")
    pd.DataFrame(results).to_csv(folder/"validation.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=range(3))
    train(parser.parse_args().seed)
