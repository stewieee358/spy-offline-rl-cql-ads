"""Read-only experiment visualization. No trainer or optimizer is constructed."""
import argparse
import itertools
import json
import re
from pathlib import Path

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.market import FEATURES, REGIMES, features, digest

INK = "#172e46"
MUTED = "#50657b"
COLORS = {"Hold": INK, "CQL": "#2165bb", "ADS": "#c45113", "Regime_ADS": "#00816f"}
LABEL = {"Hold":"Buy-and-Hold", "CQL":"CQL", "ADS":"Simplified ADS", "Regime_ADS":"Regime-aware ADS"}
METHODS = list(LABEL)[1:]
SHADE = {"bull":"#d1eee5", "sideways":"#ebeff5", "bear":"#f9d4c9"}
PINK = "#aa2169"
DEFAULT = {"prices":"data/SPY.csv", "scaler":"data/scaler.json",
           "hold":"artifacts/spy/test/Hold_reference.csv",
           "runs":[{"name":"binary", "root":"artifacts/spy", "offline":"data/offline.npz"},
                   {"name":"five", "root":"artifacts/five", "offline":"data/offline_five.npz"}]}
mpl.rcParams.update({"font.size":10, "text.color":INK, "axes.labelcolor":INK, "axes.titlecolor":INK,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#becbd5",
    "axes.titleweight":"bold","axes.titlepad":8,"xtick.color":MUTED,"ytick.color":MUTED,
    "legend.frameon":False, "pdf.fonttype":42, "axes.axisbelow":True, "grid.color":"#dfe6eb"})
READ = {}


def track(path):
    p = Path(path)
    if str(p) not in READ:
        READ[str(p)] = digest(p)
    return p


def verify(path, hashes):
    p = track(path)
    if hashes and READ[str(p)] not in hashes.values():
        raise ValueError(f"File differs from frozen inputs: {p}")


def read(path, **kwargs):
    return pd.read_csv(track(path), **kwargs)


def load(path):
    return json.loads(track(path).read_text(encoding="utf8"))


def network(path, widths):
    layers = []
    for i,(a,b) in enumerate(zip(widths,widths[1:])):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a,b))
    net = nn.Sequential(*layers)
    net.load_state_dict(torch.load(track(path),map_location="cpu",weights_only=True))
    return net.eval()


def path_frame(path, market, cost):
    df = read(path,parse_dates=["decision","execution"])
    idx = market.index.get_indexer(df.decision)
    if (idx < 0).any() or not np.all(np.diff(idx)==1) or not market.index[idx+1].equals(pd.Index(df.execution)):
        raise ValueError(f"Invalid calendar alignment: {path}")
    obs = market.iloc[idx]
    df["close"] = obs.Close.values
    np.testing.assert_array_equal(df.regime,np.array(REGIMES)[obs.regime])
    op = market.Open.values[idx+1]
    night = op / df.close
    before = 1-df.old+df.old*night
    pre = df.old*night/before
    day = market.Close.values[idx+1]/op
    intraday = 1-df.action+df.action*day
    np.testing.assert_allclose(df.old,np.r_[0,(df.action*day/intraday).values[:-1]],atol=1e-10)
    np.testing.assert_allclose(df.turnover,(df.action-pre).abs(),atol=1e-10)
    np.testing.assert_allclose(df.net,before*(1-cost*df.turnover)*intraday-1,atol=1e-10)
    np.testing.assert_allclose(df.nav,(1+df.net).cumprod(),atol=1e-10)
    df["dd"] = df.nav / df.nav.cummax().clip(lower=1)-1
    df["event"] = np.select([(pre==0)&(df.action>0),(pre>0)&(df.action==0),df.turnover>1e-10],
                            ["entry","exit","rebalance"],default="none")
    return df


@torch.inference_mode()
def infer(net, df, x, grid):
    result = []
    for name,pos in [("path",df.old.values),("cash",np.zeros(len(df))),("invested",np.ones(len(df)))]:
        inputs = np.column_stack([x,pos]).astype("float32")
        q = net(torch.from_numpy(inputs)).numpy()
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite Q output")
        chosen = grid[q.argmax(1)]
        if name=="path":
            np.testing.assert_allclose(chosen,df.action,atol=1e-7)
        scores = np.sort(q,axis=1)
        tab = pd.DataFrame(q,columns=[f"q{i}" for i in range(len(grid))])
        tab["decision"] = df.decision
        tab["position"] = pos
        tab["state"] = name
        tab["chosen"] = chosen
        tab["margin"] = scores[:,-1]-scores[:,-2]
        tab["spread"] = q[:,-1]-q[:,0]
        result.append(tab)
    return pd.concat(result,ignore_index=True)


class Run:
    def __init__(self, spec, cfg, market, scaler, selected):
        self.name = spec["name"]
        if not re.fullmatch("[a-zA-Z0-9_-]+",self.name):
            raise ValueError("Use a short filename-safe name")
        self.root = root = Path(spec["root"])
        lock = load(root/"freeze.json") if (root/"freeze.json").exists() else {}
        frozen = lock.get("hashes",lock.get("sha256",{}))
        self.seeds = sorted(int(p.name) for p in (root/"main").iterdir()
                            if p.is_dir() and p.name.isdigit() and (not selected or int(p.name) in selected))
        if not self.seeds or (selected and set(selected)!=set(self.seeds)):
            raise ValueError(f"Missing requested seeds in {root}")
        scores = read(root/"test"/"scores.csv")
        paths, qs, logs, vals = [],[],[],[]
        for seed in self.seeds:
            folder = root/"main"/str(seed)
            verify(folder/"config.json",frozen)
            config = load(folder/"config.json")
            for path in [cfg["prices"],cfg["scaler"],spec["offline"]]:
                verify(path,config.get("hashes"))
            grid = np.array(config.get("targets",np.linspace(0,1,config["architecture"][-1])))
            if seed == self.seeds[0]:
                self.grid = grid
                self.block = config["sample"][1]
                self.cost = config["cost"]
                self.hold = path_frame(cfg["hold"],market,self.cost)
                self.dates = pd.DatetimeIndex(self.hold.decision)
                self.title = f"{len(grid)} targets" + ("  /  exploratory" if config.get("exploratory") else "")
            np.testing.assert_array_equal(grid,self.grid)
            if (config["sample"][1],config["cost"])!=(self.block,self.cost):
                raise ValueError("Mixed block sizes or costs")
            vals.append(read(folder/"validation.csv").assign(seed=seed))
            x = ((market.loc[self.dates,FEATURES]-pd.Series(scaler["mean"]))/pd.Series(scaler["std"])).values
            for method in METHODS:
                df = path_frame(root/"test"/f"{method}_{seed}.csv",market,self.cost)
                np.testing.assert_array_equal(df.decision,self.dates)
                row = scores[(scores.method==method)&(scores.seed.astype(str)==str(seed))].iloc[0]
                np.testing.assert_allclose([df.nav.iloc[-1]-1,-df.dd.min(),df.action.mean()],
                                           [row.total,row.drawdown,row.exposure],atol=1e-10)
                checkpoint = folder/f"{method}.pt"
                verify(checkpoint,frozen)
                net = network(checkpoint,config["architecture"])
                qs.append(infer(net,df,x,grid).assign(seed=seed,method=method))
                paths.append(df.assign(seed=seed,method=method))
                log = read(folder/f"{method}.csv")
                np.testing.assert_array_equal(log.step,np.arange(1,config["steps"]+1))
                logs.append(log.assign(seed=seed,method=method))
        self.paths,self.q,self.logs,self.val = [pd.concat(items,ignore_index=True) for items in (paths,qs,logs,vals)]
        self.paths["disagree"] = self.paths.groupby(["seed","decision"]).action.transform("nunique")>1
        with np.load(track(spec["offline"])) as d:
            n = len(d["date"])//self.block*self.block
            train = pd.DataFrame(dict(action=grid[d["action"][:n].flatten()],
                                       regime=np.repeat(np.array(REGIMES)[d["regime"][:n]], d["action"].shape[1])))
            self.blocks = n//self.block
        self.util = utilization(self,train)
        self.agreement = agreement(self)


def utilization(r,train):
    sources = [("Offline","pool",train)] + [(m,str(s),df) for (m,s),df in r.paths.groupby(["method","seed"],sort=False)]
    rows = []
    for m,s,df in sources:
        for regime in ["all",*REGIMES]:
            a = df.action if regime=="all" else df.action[df.regime==regime]
            for w in r.grid:
                rows.append((m,s,regime,w,(a==w).sum(),len(a),(a==w).mean()))
    return pd.DataFrame(rows,columns=["method","seed","regime","weight","count","total","share"])


def agreement(r):
    out = []
    for (seed,state),df in r.q.groupby(["seed","state"]):
        a = df.pivot(index="decision",columns="method",values="chosen")
        for i,(m,n) in enumerate(itertools.combinations(METHODS,2)):
            gap = (a[m]-a[n]).abs()
            out.append(dict(seed=seed,state=state,pair=i,left=m,right=n,dates=len(a),
                            disagreements=(gap>0).sum(),agreement=(gap==0).mean(),mean_gap=gap.mean()))
    return pd.DataFrame(out)

def panel(rows,cols,title,subtitle,footer,height=8,**kwargs):
    fig,axes = plt.subplots(rows,cols,squeeze=False,figsize=(14,height),**kwargs)
    fig.subplots_adjust(left=.09,right=.965,top=1-1.38/height,bottom=.86/height,hspace=.32,wspace=.22)
    fig.text(.045,1-.43/height,title,weight="bold",size=20)
    fig.text(.046,1-.77/height,subtitle,size=11,color=MUTED)
    fig.text(.046,.19/height,footer,size=9.5,color=MUTED)
    for ax in axes.flat:
        ax.grid(axis="y",lw=.65)
        ax.tick_params(length=0,pad=5)
    return fig,axes


def legend(fig,handles,columns=None):
    fig.legend(handles=handles,ncol=columns or len(handles),loc="upper center",
               bbox_to_anchor=(.52,1-.83/fig.get_figheight()),columnspacing=1.65,fontsize=10)


def method_keys(methods=METHODS):
    return [Line2D([],[],lw=2.5,color=COLORS[m],label=LABEL[m]) for m in methods]


def calendar(ax,dates):
    locator = mdates.AutoDateLocator(minticks=4,maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlim(dates[0],dates[-1])


def performance(r,save,limits):
    series = []
    for m,s,df in [("Hold",-1,r.hold),*[(m,s,d) for (m,s),d in r.paths.groupby(["method","seed"])]]:
        series.append(pd.DataFrame(dict(method=m,seed=s,date=pd.DatetimeIndex([r.dates[0],*df.execution]),
                     nav=np.r_[1,df.nav],dd=np.r_[0,df.dd],net=np.r_[0,df.net],turnover=np.r_[0,df.turnover])))
    data = pd.concat(series,ignore_index=True)
    for key in ["nav","dd"]:
        grouped = data.groupby(["method","date"])[key]
        for stat in ("min","mean","max"):
            data[key+"_"+stat] = grouped.transform(stat)
    styles = ["--",":","-."]
    fig,axes = panel(2,4,"Net portfolio performance   /   "+r.title,
        f"SPY   ·   {r.dates[0].year}–{r.dates[-1].year}   ·   {r.cost*10000:g} bp on turnover   ·   common scales across action grids",
        "Bands show seed extrema. Drawdown uses each path’s running peak, including starting wealth. Buy-and-Hold has one path.",
        height=7.8,sharex=True,sharey="row")
    legend(fig,[Line2D([],[],lw=1.3,ls=styles[i%3],color=INK,label=f"Seed {s}") for i,s in enumerate(r.seeds)]+
           [Line2D([],[],lw=2.6,color=INK,label="Seed mean"),Patch(color="#c9d8e7",label="Min–max")])
    for j,m in enumerate(LABEL):
        for i,key in enumerate(["nav","dd"]):
            ax = axes[i,j]
            z = data[data.method==m].pivot(index="date",columns="seed",values=key)
            if not i:
                ax.set_title(LABEL[m],color=COLORS[m])
            if m!="Hold":
                ax.fill_between(z.index,z.min(axis=1),z.max(axis=1),color=COLORS[m],alpha=.15)
                for k,s in enumerate(z):
                    ax.plot(z.index,z[s],color=COLORS[m],lw=1,ls=styles[k%3],alpha=.8)
            ax.plot(z.index,z.mean(axis=1),color=COLORS[m],lw=2)
            ax.set_ylim(limits[i])
            if i:
                ax.yaxis.set_major_formatter(PercentFormatter(1,1))
            calendar(ax,z.index)
    axes[0,0].set_ylabel("Wealth per $1")
    axes[1,0].set_ylabel("Drawdown")
    fig.subplots_adjust(wspace=.1,hspace=.13)
    save(r.name+"_performance",fig,data)


def trades(r,seed,save):
    data = r.paths[r.paths.seed==seed].copy()
    price = data[data.method=="CQL"]
    diff = price[price.disagree]
    spans = [part for _,part in diff.groupby(diff.decision.ne(diff.execution.shift()).cumsum())]
    ranges = [str(d.decision.iloc[0].date()) + (" to "+str(d.decision.iloc[-1].date()) if len(d)>1 else "")
              for d in spans]
    detail = "   ·   ".join(ranges) if len(ranges)<=3 else "See CSV for individual dates"
    title = f"SPY and target weights   /   {r.title}   /   seed {seed}"
    fig,axes = panel(4,1,title,
        f"Decision close   ·   next-open execution   ·   {len(diff)} dates with different targets   {detail}",
        "Magenta shading marks disagreement along actual paths. Triangles mark moves into or out of cash. Diamonds mark other trades, including drift corrections.",
        height=8.3,sharex=True,gridspec_kw={"height_ratios":[2.1,1,1,1]})
    fig.subplots_adjust(left=.15,hspace=.13)
    legend(fig,[Patch(color=c,label=k.title()) for k,c in SHADE.items()]+
           [Line2D([],[],marker=s,ls="",color=INK,label=t) for s,t in zip("^vD",["Entry","Exit","Rebalance"])]+
           [Patch(color=PINK,alpha=.45,label="Disagreement")])
    ax = axes[0,0]
    edges = [*r.dates,price.execution.iloc[-1]]
    for _,group in price.groupby(price.regime.ne(price.regime.shift()).cumsum()):
        ax.axvspan(group.decision.iloc[0],group.execution.iloc[-1],color=SHADE[group.regime.iloc[0]],lw=0)
    ax.plot(r.dates,price.close,color=INK,lw=1.55)
    ax.set_ylabel("Adjusted close ($)")
    for i,m in enumerate(METHODS):
        v = data[data.method==m]
        ax = axes[i+1,0]
        for part in spans:
            ax.axvspan(part.decision.iloc[0],part.execution.iloc[-1],color=PINK,alpha=.14,lw=0)
            ax.axvline(part.decision.iloc[0],color=PINK,lw=1.1)
        ax.step(edges,[*v.action,v.action.iloc[-1]],where="post",color=COLORS[m],lw=1.8)
        for key,marker in zip(["entry","exit","rebalance"],"^vD"):
            z = v[v.event==key]
            ax.scatter(z.decision,z.action,marker=marker,s=48,c=INK,edgecolors="white",lw=.7,zorder=4)
        ax.set_yticks(r.grid if len(r.grid)<=5 else [0,.5,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_ylim(-.15,1.15)
        ax.set_ylabel(LABEL[m].replace(" ADS","\nADS"),rotation=0,ha="right",va="center",
                      color=COLORS[m],weight="bold",labelpad=12)
        ax.tick_params(labelsize=9)
    calendar(ax,edges)
    save(f"{r.name}_trades_s{seed}",fig,data)


STATES = {"path":"Actual holdings","cash":"Shared cash state","invested":"Shared invested state"}


def qplots(r,save):
    if len(r.grid)==2:
        fig,axes = panel(len(r.seeds),3,"Q advantage of investing   /   "+r.title,
            "Q(100%) minus Q(0%)   ·   positive values favor investing   ·   final checkpoints",
            "First column uses each policy’s holdings. Other columns fix exposure for every method. Near-identical curves can overlap.",
            height=3+1.95*len(r.seeds),sharey=True,sharex=True)
        legend(fig,method_keys())
        for i,seed in enumerate(r.seeds):
            for j,(state,label) in enumerate(STATES.items()):
                ax = axes[i,j]
                data = r.q[(r.q.seed==seed)&(r.q.state==state)]
                ax.axhline(0,color=INK,ls=":",lw=1)
                for k,m in enumerate(METHODS):
                    v = data[data.method==m]
                    ax.plot(v.decision,v.spread,color=COLORS[m],lw=1.35,ls=["-","--",":" ][k],
                            marker="os^"[k],markevery=(k*19,65),ms=3)
                if not i:
                    ax.set_title(label)
                if not j:
                    ax.set_ylabel(f"Seed {seed}   /   ΔQ")
                calendar(ax,r.dates)
        save(r.name+"_q_spreads",fig,r.q)
        return
    qcols = [f"q{i}" for i in range(len(r.grid))]
    lo,hi = r.q[qcols].values.min(),r.q[qcols].values.max()
    x = mdates.date2num(r.dates)
    edges = np.r_[x,x[-1]+1]
    for seed in r.seeds:
        fig,axes = panel(3,3,f"Action values   /   {r.title}   /   seed {seed}",
             "Final checkpoint Q-values   ·   white trace marks the greedy target in each state   ·   same color scale across seeds",
             "Rows show target weights from cash to fully invested. Only the actual-holdings column shows recorded decisions. Fixed-position states are diagnostic.",
             height=8.3,sharex=True,sharey=True)
        fig.subplots_adjust(left=.14,right=.9,wspace=.09,hspace=.22)
        data = r.q[r.q.seed==seed]
        for i,m in enumerate(METHODS):
            for j,(state,label) in enumerate(STATES.items()):
                ax = axes[i,j]
                ax.grid(False)
                v = data[(data.method==m)&(data.state==state)]
                mesh = ax.pcolormesh(edges,np.arange(len(r.grid)+1)-.5,v[qcols].values.T,
                                     cmap="viridis",vmin=lo,vmax=hi,rasterized=True)
                idx = np.searchsorted(r.grid,v.chosen)
                for color,lw in [("#102337",2.7),("white",1.35)]:
                    ax.step(edges,np.r_[idx,idx[-1]],where="post",color=color,lw=lw)
                ax.set_yticks(range(len(r.grid)),[f"{w:.0%}" for w in r.grid])
                if not i:
                    ax.set_title(label)
                if not j:
                    ax.set_ylabel(LABEL[m].replace(" ADS","\nADS"),weight="bold",rotation=0,ha="right",
                                  va="center",color=COLORS[m],labelpad=9)
                calendar(ax,edges)
        fig.colorbar(mesh,cax=fig.add_axes([.92,.2,.013,.54]),label="Q-value")
        save(f"{r.name}_q_heatmap_s{seed}",fig,data)

def policy(r,save):
    fig,axes = panel(1,3,"Action utilization   /   "+r.title,
        "Share of actions within each regime   ·   training pool versus test decisions by seed",
        "Training counts include all four behavior trajectories in complete blocks. A dash means no observations. Percentages are rounded.",
        height=5+.36*len(r.seeds)*3,sharey=True)
    fig.subplots_adjust(left=.2,wspace=.08,top=.84)
    for i,regime in enumerate(["bull","sideways","bear"]):
        ax = axes[0,i]
        v = r.util[r.util.regime==regime]
        rows = v.drop_duplicates(["method","seed"])
        y = [("Training pool" if t.method=="Offline" else f"{LABEL[t.method]}  ·  seed {t.seed}")
             for t in rows.itertuples()]
        z = v.share.values.reshape(len(y),-1)
        tile(ax,z,y,[f"{w:.0%}" for w in r.grid],lambda a:"0" if a==0 else f"{a:.1%}",0,1)
        ax.set_title(f"{regime.title()}    /    {rows.total.iloc[0]:,} train    ·    {rows.total.iloc[1]:,} test",fontsize=10)
        for k in range(1,len(y),len(r.seeds)):
            ax.axhline(k-.5,color="white",lw=2)
    save(r.name+"_action_shares",fig,r.util)
    fig,axes = panel(1,3,"Target agreement   /   "+r.title,
        "Exact match across decision dates   ·   cell labels show agreement   ·   darker cells indicate more disagreements",
        "A = CQL    B = Simplified ADS    C = Regime-aware ADS. Shared states hold features and exposure identical across methods.",
        height=3.3+.85*len(r.seeds),sharey=True)
    fig.subplots_adjust(top=.76)
    for j,(state,label) in enumerate(STATES.items()):
        tab = r.agreement[r.agreement.state==state].pivot(index="seed",columns="pair",values="agreement")
        tile(axes[0,j],1-tab.values,[f"Seed {s}" for s in tab.index],["A / B","A / C","B / C"],
             lambda v:f"{1-v:.2%}",0,max(.01,1-r.agreement.agreement.min()))
        axes[0,j].set_title(label)
    save(r.name+"_agreement",fig,r.agreement)
    fig,axes = panel(len(r.seeds),3,"Greedy decision margins   /   "+r.title,
        "Highest Q minus second-highest Q   ·   empirical distribution over decision dates",
        "Low margins indicate close action values. A margin is a score difference, not a probability. Each point on the curve represents a decision date.",
        height=3.1+1.9*len(r.seeds),sharex=True,sharey=True)
    legend(fig,method_keys())
    for i,s in enumerate(r.seeds):
        for j,(state,label) in enumerate(STATES.items()):
            ax = axes[i,j]
            for k,m in enumerate(METHODS):
                a = r.q[(r.q.method==m)&(r.q.seed==s)&(r.q.state==state)].margin.sort_values()
                ax.plot(a,np.arange(1,len(a)+1)/len(a),color=COLORS[m],lw=1.6,
                        ls=["-","--",":"][k],marker="os^"[k],ms=3,markevery=(k*20,70))
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.set_xlim(left=0)
            if not i:
                ax.set_title(label)
            if not j:
                ax.set_ylabel(f"Seed {s}")
            if i==len(r.seeds)-1:
                ax.set_xlabel("Q margin")
    save(r.name+"_margins",fig,r.q[["seed","method","state","decision","position","chosen","margin"]])


def tile(ax,z,y,x,fmt,lo,hi):
    ax.grid(False)
    ax.imshow(z,cmap="Blues",vmin=lo,vmax=hi,aspect="auto")
    ax.set_xticks(range(len(x)),x)
    ax.set_yticks(range(len(y)),y)
    for (i,j),val in np.ndenumerate(z):
        ax.text(j,i,fmt(val) if np.isfinite(val) else "–",ha="center",va="center",fontsize=10,
                color="white" if val>lo+.54*(hi-lo) else INK)


def learning(runs,window,save):
    for kind,title,keys in [
        ("training","Training objectives",[("objective","Update loss"),("td_mse","TD mean squared error"),("penalty","Conservative penalty")]),
        ("validation","External validation",[("annual","Annualized return"),("sharpe","Sharpe ratio"),("exposure","Exposure")]),
        ("splits","Adversarial block selection",[("norm_error","Normalized held-out error"),("js","Selected regime divergence"),("changed","Winner changed by bonus")])]:
        val = kind=="validation"
        methods = METHODS[1:] if kind=="splits" else METHODS
        subtitle = ("Recorded validation checkpoints" if val else f"Non-overlapping {window}-update means")
        notes = {"splits":"JS is divided by ln(2). Changes compare the selected block with the error-only winner at the same weights. Baseline CQL has no split.",
                 "training":"TD and penalty use the full sampled batch. The ADS update loss uses the winning split. Penalty scales differ with the action count.",
                 "validation":"No interpolation of missing metrics. Returns are net of costs. Shading shows the range across seeds at each recorded step."}
        fig,axes = panel(len(runs),3,title,subtitle+"   ·   lines show seed means and bands show seed extrema",
                         notes[kind],height=2.65+2.6*len(runs),sharey="col",sharex=True)
        legend(fig,method_keys(methods))
        tables = []
        for i,r in enumerate(runs):
            df = (r.val if val else r.logs).copy()
            df = df[df.method.isin(methods)].copy()
            if kind=="splits":
                df["changed"] = df.block!=df.error_winner
            df["window_end"] = df.step if val else (((df.step-1)//window+1)*window).clip(upper=df.step.max())
            tables.append(df.assign(run=r.name))
            avg = df.groupby(["method","seed","window_end"])[[k for k,_ in keys]].mean().reset_index()
            for j,(key,label) in enumerate(keys):
                ax = axes[i,j]
                for k,m in enumerate(methods):
                    z = avg[avg.method==m].pivot(index="window_end",columns="seed",values=key)
                    ax.fill_between(z.index,z.min(axis=1),z.max(axis=1),color=COLORS[m],alpha=.085)
                    ax.plot(z.index,z.mean(axis=1),color=COLORS[m],marker="os^"[k],lw=1.6,ms=4,
                            markevery=1 if val else (k%len(z),len(methods)),ls=["-","--",":"][k])
                if i==0:
                    ax.set_title(label)
                if not j:
                    ax.set_ylabel(r.title.replace("  /  ","\n"),weight="bold")
                if val:
                    ax.set_xticks(z.index)
                if key in ("changed","annual","exposure"):
                    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
                if i==len(runs)-1:
                    ax.set_xlabel("Optimizer updates")
        save(kind,fig,pd.concat(tables,ignore_index=True))
    fig,axes = panel(len(runs),2,"Which training blocks were held out?",
        "Selection frequency conditional on being a candidate   ·   pooled across seeds   ·   ordered by training date",
        "Both ADS variants see the same draws. The dashed line is the uniform-choice reference. Missing blocks have no candidate appearances.",
        height=2.6+2.45*len(runs),sharex="col",sharey=True)
    legend(fig,method_keys(METHODS[1:]))
    rows = []
    for i,r in enumerate(runs):
        for j,m in enumerate(METHODS[1:]):
            ax = axes[i,j]
            counts = []
            for s in r.seeds:
                folder = r.root/"main"/str(s)
                config = load(folder/"config.json")
                drawfile = folder/"draws.npy"
                if not drawfile.exists():
                    drawfile = Path(config["draw_source"].replace(chr(92),"/"))
                verify(drawfile,config.get("hashes"))
                draws = np.load(drawfile)
                log = r.logs[(r.logs.seed==s)&(r.logs.method==m)]
                np.testing.assert_array_equal(draws[np.arange(len(log)),log.block.astype(int)],log.held_block)
                counts.append(pd.DataFrame(dict(run=r.name,method=m,seed=s,block=np.arange(r.blocks),
                        offered=np.bincount(draws.ravel(),minlength=r.blocks),
                        selected=np.bincount(log.held_block.astype(int),minlength=r.blocks))))
            table = pd.concat(counts)
            rows.append(table)
            totals = table.groupby("block")[["offered","selected"]].sum()
            ax.bar(totals.index,totals.selected/totals.offered,width=.9,color=COLORS[m])
            ax.axhline(1/draws.shape[1],color=INK,ls="--",lw=1)
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            if not i:
                ax.set_title(LABEL[m])
            if not j:
                ax.set_ylabel(r.title.replace("  /  ","\n"))
            if i==len(runs)-1:
                ax.set_xlabel("Training block ID")
    save("block_selection",fig,pd.concat(rows,ignore_index=True))

def distribution(runs,save):
    fig,axes = panel(len(runs),1,"Training and test target weights",
        "Offline pool versus pooled decisions across all seeds   ·   the training pool includes all four behavior trajectories",
        "The callout counts interior targets across all three learned methods. Zero counts reflect saved decisions, not missing data.",
        height=2.7+2.7*len(runs),sharey=True)
    palette = {"Offline":"#738297",**COLORS}
    legend(fig,[Patch(color=palette[m],label=LABEL.get(m,"Offline pool")) for m in ["Offline",*METHODS]])
    tables = []
    for i,r in enumerate(runs):
        ax = axes[i,0]
        tab = r.util[r.util.regime=="all"].groupby(["method","weight"],as_index=False)[["count","total"]].sum()
        tab["share"] = tab["count"]/tab.total
        tables.append(tab.assign(run=r.name))
        for j,m in enumerate(["Offline",*METHODS]):
            z = tab[tab.method==m]
            bars = ax.bar(np.arange(len(z))+(j-1.5)*.205,z.share,.19,color=palette[m])
            ax.bar_label(bars,labels=[f"{a:.1%}" if a else "0" for a in z.share],padding=2,fontsize=9)
        if len(r.grid)>2:
            learned = tab[tab.method!="Offline"]
            count = learned.loc[learned.weight.between(0,1,inclusive="neither"),"count"].sum()
            ax.text(.5,.67,f"Intermediate targets selected on {count:,} of {learned['count'].sum():,} decisions",
                    ha="center",transform=ax.transAxes,color=INK,weight="bold",
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
        ax.set_xticks(np.arange(len(r.grid)),[f"{w:.0%}" for w in r.grid])
        ax.set_ylim(0,1.12)
        ax.set_ylabel(r.title.replace("  /  ","\n"),weight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    save("action_distribution",fig,pd.concat(tables,ignore_index=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path)
    p.add_argument("--out",type=Path,default=Path("visualizations"))
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--window",type=int,default=100)
    p.add_argument("--dpi",type=int,default=180)
    args = p.parse_args()
    if args.window<1 or args.dpi<72:
        p.error("Window must be positive and DPI at least 72")
    cfg = load(args.config) if args.config else DEFAULT
    torch.set_num_threads(1)
    market = features(read(cfg["prices"],parse_dates=["Date"],index_col="Date"))
    runs = [Run(spec,cfg,market,load(cfg["scaler"]),args.seeds) for spec in cfg["runs"]]
    if not runs or len(set(r.name for r in runs))!=len(runs):
        raise ValueError("Supply distinct experiment names")
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()) and not (out/"visualization.json").exists():
        raise ValueError("Choose an empty folder or an existing visualization output")
    pages = []
    def save(name,fig,df):
        for ext in ["png","pdf"]:
            fig.savefig(out/f"{name}.{ext}",dpi=args.dpi,facecolor="white")
        df.to_csv(out/f"{name}.csv",index=False)
        plt.close(fig)
        pages.append(name)
        print(name,len(df),flush=True)

    curves = pd.concat([d for r in runs for d in (r.paths,r.hold)])
    limits = [(min(1,curves.nav.min())-.04,curves.nav.max()+.05),(curves.dd.min()-.012,.008)]
    for r in runs:
        performance(r,save,limits)
        for s in r.seeds:
            trades(r,s,save)
        qplots(r,save)
        policy(r,save)
    distribution(runs,save)
    learning(runs,args.window,save)
    book = fitz.open()
    for name in pages:
        with fitz.open(out/f"{name}.pdf") as page:
            book.insert_pdf(page)
    book.set_toc([[1,name.replace("_"," ").title(),i+1] for i,name in enumerate(pages)])
    book.save(out/"figures.pdf",garbage=4,deflate=True)
    book.close()
    index = ["# SPY figure collection","","[All figures](figures.pdf)","","| Figure | Image | Vector | Values |","|---|---|---|---|"]
    index += [f"| {n.replace('_',' ')} | [PNG]({n}.png) | [PDF]({n}.pdf) | [CSV]({n}.csv) |" for n in pages]
    (out/"index.md").write_text("\n".join(index),encoding="utf8")
    assert all(digest(path)==v for path,v in READ.items())
    manifest = dict(config=cfg,window=args.window,dpi=args.dpi,seeds={r.name:r.seeds for r in runs},
                    figures=pages,inputs=READ,verified_decisions=sum(len(r.paths) for r in runs),
                    versions=dict(torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
                                  matplotlib=mpl.__version__,pymupdf=fitz.VersionBind))
    (out/"visualization.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(len(pages),"figures,",manifest["verified_decisions"],"choices verified")


if __name__=="__main__":
    main()
