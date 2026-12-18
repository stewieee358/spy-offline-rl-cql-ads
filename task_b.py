"""Paired Task B study. Train and freeze all models before any test replay."""
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from five_runs import FiveLearner, evaluate, summary, pool, Batch
from src.five import market, TASK_A_ROOT, TASK_A_FILE
from src.market import digest

ROOT = Path("artifacts/tasks/B")
A2 = TASK_A_ROOT / "A2/main"
CASES = {"CQL": (None, None)}
for rate in (.001, .01, .05):
    for method, bonus in [("ADS", 0.), ("Regime_ADS", 1.)]:
        CASES[f"{method}_{rate}"] = (bonus, rate)


def train():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fields, n, source = pool("redesigned")
    assert source == TASK_A_FILE and n == 173
    valid = market("2019", "2022")
    assert valid[0].execution.max().year == 2022
    hashes = {str(p): digest(p) for p in [
        source, "data/SPY.csv", "data/scaler.json", "task_b.py", "src/five.py",
        "src/market.py", "src/learning.py", "five_runs.py", "experiment.py"]}
    draws = []
    for seed in range(3):
        folder = A2 / str(seed)
        cfg = json.loads((folder/"config.json").read_text())
        assert cfg["cql_weight"] == 1 and cfg["steps"] == 2000 and cfg["seed"] == seed
        for file in (source,Path("data/SPY.csv"),Path("data/scaler.json"),folder/"draws.npy"):
            assert digest(file) == cfg["hashes"][file.as_posix()]
            hashes[file.as_posix()] = digest(file)
        ids = np.load(folder/"draws.npy")
        assert ids.shape == (2000,5) and ids.min() >= 0 and ids.max() < n
        assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
        draws.append(torch.from_numpy(ids))
    ROOT.mkdir(exist_ok=False,parents=True)
    spec = dict(cases=CASES,seeds=[0,1,2],updates=2000,validation=[2019,2022],
                test=[2023,2025],train=[2005,2018],reference="A2",alpha=1,outer_lr=.0003,
                gamma=.99, target_interval=100,cost=.001,reward_scale=100,weights=[.8,.2],
                architecture=[6,64,64,5],device="cpu",threads=1,optimizer="Adam",
                torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
                python=platform.python_version(),inputs=hashes,
                rule="All final checkpoints, no ranking or test tuning")
    (ROOT/"config.json").write_text(json.dumps(spec,indent=2))
    validation, comparisons, gradients = [], [], []
    for case,(bonus,rate) in CASES.items():
        for seed,seq in enumerate(draws):
            out = ROOT/case/str(seed)
            out.mkdir(parents=True)
            agent = FiveLearner(seed)
            agent.bonus = bonus
            rows = []
            for step,idx in enumerate(seq,1):
                probe = bonus is not None and (step==1 or step%500==0)
                batch = Batch(*(field[idx] for field in fields))
                row = agent.step(batch,inner_lr=rate,diagnostics=probe)
                if probe:
                    gradients.append(dict(case=case,seed=seed,rate=rate,block_id=int(idx[row["block"]]),
                                          **row))
                rows.append(row)
                if step%500==0:
                    daily = evaluate(agent,valid)
                    assert np.isfinite(daily.nav).all()
                    daily.to_csv(out/f"val_{step}.csv",index=False)
                    validation.append(dict(case=case,seed=seed,step=step,**summary(daily)))
            log = pd.DataFrame(rows)
            assert np.isfinite(log.objective).all()
            log.to_csv(out/"train.csv",index=False)
            torch.save(agent.net.state_dict(),out/"model.pt")
            if bonus is None:
                ref = A2/str(seed)
                old = torch.load(ref/"CQL.pt",map_location="cpu",weights_only=True)
                diff = max((v-old[k]).abs().max().item() for k,v in agent.net.state_dict().items())
                loss = pd.read_csv(ref/"CQL.csv").objective
                vdiff = {}
                for t in range(500,2001,500):
                    original = pd.read_csv(ref/f"CQL_validation_step_{t}.csv")
                    local = pd.read_csv(out/f"val_{t}.csv")
                    assert local.decision.equals(original.decision)
                    vdiff[f"changed_{t}"] = int((original.action!=local.action).sum())
                comparisons.append(dict(seed=seed,weight_max=diff,
                    objective_max=(loss-log.objective).abs().max(),**vdiff))
                pd.DataFrame(comparisons).to_csv(ROOT/"replay.csv",index=False)
                print(comparisons[-1],flush=True)
            print(case,seed,validation[-1]["annual"],flush=True)
            pd.DataFrame(validation).to_csv(ROOT/"validation.csv",index=False)
            if gradients:
                pd.DataFrame(gradients).to_csv(ROOT/"gradients.csv",index=False)
    models = sorted(ROOT.glob("*/*/model.pt"))
    assert len(models)==21 and len(gradients)==90 and len(validation)==84
    lock = {p.as_posix():digest(p) for p in models+[ROOT/"config.json",ROOT/"validation.csv"]}
    (ROOT/"freeze.json").write_text(json.dumps(lock,indent=2))


if __name__=="__main__":
    train()
