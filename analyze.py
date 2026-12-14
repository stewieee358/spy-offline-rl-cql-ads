"""Check recorded trades with a cash/share ledger and plot saved outputs only."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from matplotlib.dates import YearLocator, DateFormatter

root = Path("artifacts/spy")
out = root/"test"
names = {"Hold":"Buy-and-Hold", "CQL":"CQL", "ADS":"Simplified ADS", "Regime_ADS":"Regime-aware ADS"}
colors = ["#354357", "#196BB1", "#C34E1F", "#007D67"]
methods = list(names)[1:]


def check():
    lock = json.loads((root/"freeze.json").read_text())
    assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p,h in lock["sha256"].items())
    prices = pd.read_csv("data/SPY.csv", parse_dates=["Date"], index_col="Date")
    dates = prices.loc["2023":"2025"].index
    returns = prices.Close / prices.Close.shift(60) - 1
    labels = pd.cut(returns.loc[dates[:-1]], [-np.inf,-.05,.05,np.inf],
                    labels=["bear","sideways","bull"])
    scores = pd.read_csv(out/"scores.csv")
    traces, diffs = {}, []
    for row in scores.itertuples():
        df = pd.read_csv(out/f"{row.method}_{row.seed}.csv",parse_dates=["execution","decision"])
        assert dates[:-1].equals(pd.DatetimeIndex(df.decision)) and dates[1:].equals(pd.DatetimeIndex(df.execution))
        np.testing.assert_array_equal(labels, df.regime)
        assert df.action.isin([0,1]).all()
        np.testing.assert_array_equal(df.old, df.action.shift(fill_value=0))
        cash, shares, ledger = 1., 0., []
        for t in df.itertuples():
            op, close = prices.at[t.execution,"Open"], prices.at[t.execution,"Close"]
            if t.action and not shares:
                shares, cash = cash*.999/op, 0.
            elif not t.action and shares:
                cash, shares = shares*op*.999, 0.
            ledger.append(cash + shares*close)
        nav = np.r_[1.,ledger]
        r = np.diff(nav)/nav[:-1]
        np.testing.assert_allclose(df.nav, ledger, atol=1e-11, rtol=0)
        np.testing.assert_allclose(df.net, r, atol=1e-11, rtol=0)
        np.testing.assert_allclose([row.annual,row.sharpe,row.drawdown],
                                   [nav[-1]**(252/len(r))-1, np.sqrt(252)*r.mean()/r.std(ddof=1),
                                    np.max(1-nav/np.maximum.accumulate(nav))])
        traces[row.method,row.seed] = df
    for seed in ["0","1","2"]:
        a = traces["Regime_ADS",seed]
        for method in ["CQL","ADS"]:
            b = traces[method,seed]
            delta = a.action != b.action
            diffs.append(dict(seed=seed,comparison=method,different_decisions=delta.sum(),
                              dates=" ".join(a.decision[delta].dt.strftime("%Y-%m-%d"))))
    pd.DataFrame(diffs).to_csv(out/"differences.csv",index=False)
    assert len(traces)==10
    print("10 recorded paths verified against independent holdings ledger and metrics")
    print(diffs)
    return dates, traces


def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.23)
    ax.set_axisbelow(True)


def performance(dates, traces):
    fig = Figure(figsize=(10,6.6),layout="constrained")
    top, bottom = fig.subplots(2,1,sharex=True,gridspec_kw=dict(height_ratios=[2,1]))
    for i, (method,label) in enumerate(names.items()):
        paths = np.stack([np.r_[1.,df.nav] for (m,_),df in traces.items() if m==method])
        for ax, series in [(top,paths.mean(0)), (bottom,(paths/np.maximum.accumulate(paths,axis=1)-1).mean(0))]:
            ax.plot(dates, series, color=colors[i], label=label,lw=1.8,
                    linestyle=["-","--",":","-"][i], marker=["","o","s","^"][i],
                    markevery=(i*16,65),ms=3.5)
    top.set_title("SPY  |  Growth of $1 after trading costs",loc="left",weight="bold",fontsize=15)
    top.legend(loc="upper left",frameon=False)
    top.set_ylabel("Portfolio value")
    bottom.set_ylabel("Drawdown")
    bottom.yaxis.set_major_formatter(PercentFormatter(1,0))
    bottom.xaxis.set_major_locator(YearLocator())
    bottom.xaxis.set_major_formatter(DateFormatter("%Y"))
    bottom.set_xlim(pd.Timestamp("2023-01-01"),dates[-1])
    bottom.set_xlabel("Learned policies show daily means across three seeds. Buy-and-Hold is one path.")
    for ax in (top,bottom):
        style(ax)
    fig.savefig(out/"equity.png",dpi=145)


def diagnostics():
    means = pd.read_csv(out/"means.csv",index_col=0)
    coverage = pd.read_csv(out/"coverage.csv",index_col=0)
    windows = pd.read_csv(root/"windows.csv")
    validation = pd.read_csv(root/"validation.csv")
    stats = pd.read_csv(root/"training.csv").dropna(subset=["changed"])
    fig = Figure(figsize=(11,7),layout="constrained")
    (a,b),(c,d) = fig.subplots(2,2)
    for i,m in enumerate(methods,1):
        for ax,frame,key,metric in [(a,windows,"end","cql"),(b,validation,"step","sharpe")]:
            series = frame[frame.method==m].groupby(key)[metric].mean()
            ax.plot(series.index,series,color=colors[i],lw=1.6,marker=["","o","s","^"][i],
                    markevery=(i-1,3) if ax is a else 1,ms=5,label=names[m])
            ax.set_xlabel("Optimizer updates")
    a.set_title("Training CQL loss  ·  100-step means",loc="left")
    b.set_title("2019–2022 validation Sharpe",loc="left")
    b.set_xticks([500,1000,1500,2000])
    a.legend(frameon=False,fontsize=9)
    aware = stats[stats.method=="Regime_ADS"]
    c.bar(aware.seed, aware.changed/2000*100, color=colors[-1],width=.52)
    c.set_xticks([0,1,2],["Seed 0","Seed 1","Seed 2"])
    c.set_ylim(0,14)
    c.yaxis.set_major_formatter(PercentFormatter(100,0))
    c.set_title("Splits changed by the bonus  ·  same weights",loc="left")
    for t in aware.itertuples():
        c.text(t.seed,t.changed/20+.25,f"{int(t.changed)} / 2,000",ha="center")
    for i,m in enumerate(names):
        d.bar(np.arange(3)+(i-1.5)*.2,means.loc[m,coverage.index]*10000,
              width=.19,color=colors[i],label=names[m])
    d.set_xticks(range(3),[f"{r.title()} ({n})" for r,n in coverage.dates.items()])
    d.set_ylabel("Basis points per day")
    d.set_title("Test mean net return  ·  decision dates",loc="left")
    d.legend(frameon=False,fontsize=9)
    for ax in (a,b,c,d):
        style(ax)
    fig.suptitle("SPY diagnostics  |  Three-seed means unless shown separately",weight="bold")
    fig.savefig(out/"diagnostics.png",dpi=135)


if __name__ == "__main__":
    performance(*check())
    diagnostics()
