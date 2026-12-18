"""One frozen evaluation of Task B. No optimizer or training."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
import torch
from task_b import ROOT, CASES, TASK_A_FILE, market, summary, digest
from src.five import GRID, simulate
from src.market import snapshot, features, REGIMES
from visualize import network, path_frame

OUT = ROOT/"test"


def regions(labels):
    yield "all", np.ones(len(labels),bool)
    for label in REGIMES:
        yield label, labels == label


def distributions(case,seed,old,action,labels):
    # Arrays are date x path. Do not connect different trajectories.
    bucket = np.abs(old[...,None]-GRID).argmin(-1)
    np.testing.assert_array_equal(GRID[bucket[1:]],action[:-1])
    for label,mask in regions(labels):
        for j in range(-1,5):
            chosen = action[mask] if j<0 else action[mask][bucket[mask]==j]
            for w in GRID:
                count = int((chosen==w).sum())
                yield dict(case=case,seed=seed,regime=label,current="any" if j<0 else GRID[j],
                           target=w,count=count,n=chosen.size,
                           share=count/chosen.size if chosen.size else np.nan)


def compare(a,b,seed,paths,probes,dates):
    p,q = paths[a], paths[b]
    diff = p.action.to_numpy()!=q.action.to_numpy()
    same = np.isclose(p.old,q.old,atol=1e-10,rtol=0)
    left,right = probes[a],probes[b]
    agree = left.argmax(-1)==right.argmax(-1)
    first = np.flatnonzero(diff)
    if first.size:
        assert same[first[0]]
    def date_at(ids):
        return str(dates[ids[0]].date()) if len(ids) else None
    return dict(a=a,b=b,seed=seed,agreement=1-diff.mean(),target_gap=(p.action-q.action).abs().mean(),
                equal_start=same.sum(),initial_disagreements=(same & diff).sum(),
                different_start_disagreements=(~same & diff).sum(),first=date_at(first),
                first_reunion=date_at(np.flatnonzero(~diff & (np.arange(len(diff))>first[0]))) if first.size else None,
                shared=agree.mean(),q_mae=np.abs(left-right).mean(),
                **{f"shared_{i*25}":agree[:,i].mean() for i in range(5)})


@torch.inference_mode()
def score():
    torch.set_num_threads(1)
    lock = json.loads((ROOT/"freeze.json").read_text())
    for file,h in lock.items():
        assert digest(file)==h, file
    config = json.loads((ROOT/"config.json").read_text())
    for file,h in config["inputs"].items():
        assert digest(file)==h,file
    assert list(CASES)==list(config["cases"]) and len(lock)==23
    data = market("2023","2025")
    dec,x = data
    frame = features(snapshot())
    n = len(dec)
    assert n==751 and dec.execution.max().year==2025
    labels = np.array(REGIMES)[dec.regime]
    OUT.mkdir(exist_ok=False)
    scores,regimes,conditional,pairs,probes_all,paths_all = [],[],[],[],[],[]
    with np.load(TASK_A_FILE) as d:
        end = len(d["date"])//20*20
        conditional.extend(distributions("offline",-1,d["state"][:end,:,-1],
                           GRID[d["action"][:end]],np.array(REGIMES)[d["regime"][:end]]))
    inputs = np.column_stack([np.repeat(x[:-1],5,axis=0),np.tile(GRID,n)])
    for seed in range(3):
        paths,probes = {},{}
        for case in list(CASES)+(["Cash","Hold"] if not seed else []):
            if case in CASES:
                net = network(ROOT/case/str(seed)/"model.pt",config["architecture"])
                def greedy(s):
                    return int(net(torch.from_numpy(s)).argmax())
                values = net(torch.Tensor(inputs)).numpy().reshape(n,5,5)
                assert np.isfinite(values).all()
                probes[case] = values
                choice = GRID[values.argmax(-1)]
                margin = np.diff(np.sort(values,axis=-1)[...,-2:],axis=-1).squeeze(-1)
                tab = pd.DataFrame(values.reshape(-1,5),columns=[f"q{i}" for i in range(5)])
                probes_all.append(tab.assign(case=case,seed=seed,decision=dec.index.repeat(5),
                    regime=labels.repeat(5),current=inputs[:,-1],chosen=choice.ravel(),
                    margin=margin.ravel(),spread=tab.q4-tab.q0))
                leave0,leave1 = choice[:,0]!=0,choice[:,-1]!=1
                stay = ~leave0 & ~leave1
            else:
                def greedy(s):
                    return 4 if case=="Hold" else 0
                stay=leave0=leave1=margin=np.full(n,np.nan)
            path = OUT/f"{case}_{seed}.csv"
            simulate(data,greedy).to_csv(path,index=False)
            p = path_frame(path,frame,config["cost"])
            assert dec.index.equals(pd.DatetimeIndex(p.decision))
            np.testing.assert_array_equal(GRID[p.id],p.action)
            pre = p.old * dec.night.values / (1-p.old+p.old*dec.night.values)
            np.testing.assert_allclose(p.pre,pre,atol=1e-12)
            end = p.action*dec.day.values/(1-p.action+p.action*dec.day.values)
            np.testing.assert_allclose(p.end,end,atol=1e-12)
            if case in CASES:
                actual = net(torch.Tensor(np.c_[x[:-1],p.old])).numpy()
                np.testing.assert_array_equal(actual.argmax(1),p.id)
                p["path_margin"] = np.diff(np.sort(actual,axis=-1)[:,-2:]).ravel()
                paths[case] = p
                conditional.extend(distributions(case,seed,p.old.values,p.action.values,labels))
            paths_all.append(p.assign(case=case,seed=seed))
            scores.append(dict(case=case,seed=seed,**summary(p),
                entries=(p.event=="entry").sum(),exits=(p.event=="exit").sum(),
                rebalances=(p.event=="rebalance").sum(),invested=(p.action>0).mean(),
                cash_only=(p.action==0).all(),persistence=stay.mean(),margin=margin.mean()))
            for r,m in regions(labels):
                regimes.append(dict(case=case,seed=seed,regime=r,dates=m.sum(),
                    periods=(m & ~np.r_[False,m[:-1]]).sum(),mean_net=p.net[m].mean(),
                    exposure=p.action[m].mean(),persistence=stay[m].mean(),
                    leave_cash=leave0[m].mean(),leave_full=leave1[m].mean(),margin=margin[m].mean()))
        pairs.extend(compare(a,b,seed,paths,probes,dec.index) for a,b in combinations(CASES,2))
    s = pd.DataFrame(scores)
    s.to_csv(OUT/"scores.csv",index=False)
    means = s.groupby("case",sort=False).mean(numeric_only=True).drop(columns="seed")
    means.loc[s.groupby("case").sharpe.apply(lambda x:x.isna().any()),"sharpe"]=np.nan
    means.to_csv(OUT/"means.csv")
    for case in ("CQL","ADS_0.001","Regime_ADS_0.001"):
        wide=s[s.case.isin(CASES)].set_index(["case","seed"]).drop(columns="cash_only")
        wide.sub(wide.loc[case],level="seed").to_csv(OUT/f"delta_{case}.csv")
    for name,rows in [("regimes",regimes),("conditional",conditional),("agreement",pairs)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv",index=False)
    pd.concat(probes_all).to_csv(OUT/"probes.csv.gz",index=False)
    pd.concat(paths_all).to_csv(OUT/"paths.csv.gz",index=False)
    files = [f for f in OUT.iterdir() if f.is_file()]
    manifest = {f.name:digest(f) for f in files}
    manifest["script"] = digest("task_b_score.py")
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(means[["annual","sharpe","drawdown","annual_turnover","persistence"]])


if __name__=="__main__":
    score()
