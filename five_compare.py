"""Exploratory comparison from saved actions. Does not load or update a model."""
import itertools
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from five_evaluate import OUT, check_original
from five_runs import ROOT, BINARY, METHODS, summary
from src.market import snapshot, COST

LABEL = {"CQL":"CQL", "ADS":"Simplified ADS", "Regime_ADS":"Regime-aware ADS"}
BARS = ["#546987","#027669"]


def ledger(prices,df):
    # Independent cash and shares implementation of the target-change fee convention.
    assert list(prices.index[:-1].strftime("%Y-%m-%d")) == df.decision.tolist()
    assert list(prices.index[1:].strftime("%Y-%m-%d")) == df.execution.tolist()
    cash, shares = 1., 0.
    rows = []
    for t, price in zip(df.itertuples(), prices.iloc[1:].itertuples()):
        value = shares*price.Open
        nav = cash+value
        traded = abs(nav*t.action-value)
        after = nav-COST*traded
        shares = after*t.action/price.Open
        cash = after*(1-t.action)
        close = cash+shares*price.Close
        rows.append([close,traded/nav,shares*price.Close/close])
    rebuilt = np.array(rows)
    np.testing.assert_allclose(df.nav,rebuilt[:,0],atol=1e-11,rtol=0)
    np.testing.assert_allclose(df.turnover,rebuilt[:,1],atol=1e-11,rtol=0)
    np.testing.assert_allclose(df.net,np.diff(np.r_[1.,rebuilt[:,0]])/np.r_[1.,rebuilt[:-1,0]],atol=1e-11)
    np.testing.assert_allclose(df.old,np.r_[0.,rebuilt[:-1,2]],atol=1e-11)
    if "end" in df:
        np.testing.assert_allclose(df.end,rebuilt[:,2],atol=1e-11)


def compare():
    check_original()
    p = snapshot().loc["2023":"2025"]
    traces, scores, matches = {}, [], []
    for size,folder in [(2,BINARY/"test"),(5,OUT)]:
        for seed in range(3):
            for method in METHODS:
                df = pd.read_csv(folder/f"{method}_{seed}.csv")
                ledger(p,df)
                assert np.isin(df.action,np.linspace(0,1,size)).all()
                traces[size,seed,method] = df
                scores.append(dict(actions=size,seed=seed,method=method,**summary(df)))
    def agreement(a,b,seed,label,size):
        diff = (a.action-b.action).abs()
        same = np.isclose(a.old,b.old,atol=1e-9,rtol=0)
        matches.append(dict(actions=size,seed=seed,pair=label,days=len(a),
                            different=diff.ne(0).sum(),agreement=diff.eq(0).mean(),
                            same_input=same.sum(),different_same_input=diff[same].ne(0).sum(),
                            mean_abs_weight_gap=diff.mean()))
    for seed in range(3):
        for size in [2,5]:
            for m,n in itertools.combinations(METHODS,2):
                agreement(traces[size,seed,m],traces[size,seed,n],seed,m+" vs "+n,str(size))
        for m in METHODS:
            agreement(traces[2,seed,m],traces[5,seed,m],seed,m,"2 vs 5")
    scores = pd.DataFrame(scores)
    matches = pd.DataFrame(matches)
    scores.to_csv(ROOT/"comparison.csv",index=False)
    matches.to_csv(ROOT/"agreement.csv",index=False)
    means = scores.drop(columns="seed").groupby(["actions","method"],sort=False).mean()
    # Never silently drop cash-only seeds from the headline Sharpe.
    means["defined_seeds"] = scores.groupby(["actions","method"]).sharpe.count()
    means["sharpe_defined_only"] = means.sharpe
    means.loc[means.defined_seeds < 3, "sharpe"] = np.nan
    means.to_csv(ROOT/"means.csv")
    pairs = matches.groupby(["actions","pair"],sort=False).agg(
        days=("days","sum"), different=("different","sum"), agreement=("agreement","mean"),
        same_input=("same_input","sum"),different_same_input=("different_same_input","sum"),
        mean_abs_weight_gap=("mean_abs_weight_gap","mean"))
    pairs.to_csv(ROOT/"agreement_summary.csv")
    print("Original hashes intact. All 18 paths passed holdings checks.")
    print(means.round(6).to_string())
    print(pairs.round(6).to_string())
    print(scores.groupby("actions")[[c for c in scores if c.startswith("days_")]].sum())
    return means, pairs


def figure(means,pairs):
    fig = Figure(figsize=(11,7.5),layout="constrained")
    axes = fig.subplots(2,3)
    for ax,(metric,title,mult) in zip(axes.flat,[
            ("annual","Annualized return (%)",100),("defined_seeds","Seeds with nonzero volatility",1),
            ("drawdown","Max drawdown (%)",100),("exposure","Mean target exposure (%)",100),
            ("annual_turnover","Annual one-way turnover (× NAV)",1),
            ("different","Different ADS decisions / 2,253",1)]):
        for j,size in enumerate([2,5]):
            if metric == "different":
                vals = [pairs.loc[(str(size),"ADS vs Regime_ADS"),"different"]]
                labels = ["Simplified vs regime-aware"]
            else:
                vals = [means.loc[(size,m),metric]*mult for m in METHODS]
                labels = ["CQL","ADS","Regime\nADS"]
            bars = ax.bar(np.arange(len(vals))+(j-.5)*.36,vals,width=.34,
                          color=BARS[j],label=f"{size} targets")
            ax.bar_label(bars,fmt="%.0f" if metric in ["different","defined_seeds"] else "%.2f",padding=3,fontsize=9)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_title(title,fontsize=11,weight="bold")
        ax.set_ylim(0,ax.get_ylim()[1]*1.17)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    axes[0,1].legend(loc="upper center",bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Exploratory SPY sensitivity  |  2023–2025, three paired seeds",weight="bold",fontsize=15)
    fig.savefig(ROOT/"comparison.png",dpi=128)


if __name__ == "__main__":
    figure(*compare())
