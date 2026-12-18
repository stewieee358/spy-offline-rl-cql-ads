"""Task B diagnostics and figures from saved CSVs only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path("artifacts/tasks/B")
OUT = ROOT/"test"
FIG = ROOT/"figures"
RATES = ["0.001","0.01","0.05"]
METHODS = ["ADS","Regime_ADS"]
COLORS = ["#3465ab","#cc5829","#008476"]
NAMES = ["CQL","Simplified ADS","Regime-aware ADS"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
                     "font.size":10,"legend.frameon":False,"axes.labelcolor":"#233957",
                     "text.color":"#233957","axes.grid":True,"grid.alpha":.18,"axes.axisbelow":True})


def cases(rate):
    return ["CQL"]+[m+"_"+rate for m in METHODS]


def save(fig,name,title,legend=True):
    fig.suptitle(title,fontsize=16,fontweight="bold",y=.99)
    if legend:
        h,l = fig.axes[0].get_legend_handles_labels()
        fig.legend(h,l,loc="upper center",bbox_to_anchor=(.5,.955),ncol=len(l))
    fig.tight_layout(rect=(0,0,1,.90 if legend else .94))
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"{name}.{ext}",dpi=170)
    plt.close(fig)


def training():
    FIG.mkdir(exist_ok=True)
    g=pd.read_csv(ROOT/"gradients.csv")
    v=pd.read_csv(ROOT/"validation.csv")
    windows,stats=[],[]
    for file in ROOT.glob("*/*/train.csv"):
        case,seed=file.parent.parent.name,int(file.parent.name)
        x=pd.read_csv(file)
        assert len(x)==2000 and np.isfinite(x.objective).all()
        y=x.groupby((x.step-1)//100).mean(numeric_only=True)
        y["end"]=(y.index+1)*100
        windows.append(y.assign(case=case,seed=seed))
        stat=dict(case=case,seed=seed,first=x.objective.head(200).mean(),
                  last=x.objective.tail(200).mean(),peak=x.objective.max())
        if case!="CQL":
            changed=x.block!=x.error_winner
            assert (x.js_gain+1e-7>=x.error_gap).all()
            stat.update(overrides=changed.mean(),error_span=x.error_span.mean(),
                        js_span=x.js_span.mean(),selected_js=x.js.mean(),
                        selected_error=x.norm_error.mean(),gap=x.error_gap[changed].mean(),
                        gain=x.js_gain[changed].mean())
        stats.append(stat)
    w=pd.concat(windows,ignore_index=True)
    w.to_csv(ROOT/"windows.csv",index=False)
    pd.DataFrame(stats).to_csv(ROOT/"training_stats.csv",index=False)
    assert len(w)==420 and len(v)==84 and len(g)==90
    fig,axs=plt.subplots(4,3,figsize=(13,10),sharey="row")
    for j,rate in enumerate(RATES):
        for case,c,label in zip(cases(rate),COLORS,NAMES):
            for i,key in enumerate(["objective","td_mse","cql_penalty_raw","annual"]):
                a=axs[i,j]
                data,t=(v,"step") if i==3 else (w,"end")
                z=data[data.case==case].groupby(t)[key]
                a.plot(z.mean(),color=c,label=label,lw=1.8)
                a.fill_between(z.mean().index,z.min(),z.max(),color=c,alpha=.09)
                if not j:
                    a.set_ylabel(["Objective","TD MSE","CQL penalty","Validation return (ann.)"][i])
                if i==3:
                    a.yaxis.set_major_formatter(PercentFormatter(1))
                    a.set_xlabel("Updates")
        axs[0,j].set_title("Inner rate "+rate)
    save(fig,"training","Training and external validation   |   Seed means and ranges")
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,key,title in zip(axs.flat,["cosine","grad_gap","relative_step","overrides"],
                           ["Gradient cosine vs same-state CQL","Relative gradient difference",
                            "Relative inner step","Selections changed by regime bonus"]):
        data=pd.DataFrame(stats) if key=="overrides" else g
        for j,m in enumerate(METHODS):
            for i,rate in enumerate(RATES):
                y=data[data.case==m+"_"+rate][key]
                xx=i+(j-.5)*.23
                ax.scatter(np.full(len(y),xx),y,s=18,alpha=.35,c=COLORS[j+1])
                ax.plot([xx-.08,xx+.08],[y.mean()]*2,color=COLORS[j+1],lw=3,
                        label=NAMES[j+1] if i==0 else None)
        ax.set_xticks(range(3),RATES)
        ax.set_title(title)
        if key=="relative_step": ax.set_yscale("log")
        if key=="overrides": ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,"adaptation","Inner rate and gradient diagnostics")


def results():
    p=pd.read_csv(OUT/"paths.csv.gz",parse_dates=["decision","execution"])
    pairs=pd.read_csv(OUT/"agreement.csv")
    scores=pd.read_csv(OUT/"scores.csv")
    fig,axs=plt.subplots(2,3,figsize=(14,7),sharey="row")
    for j,rate in enumerate(RATES):
        for i,key in enumerate(["nav","dd"]):
            a=axs[i,j]
            for case,c,label in zip(cases(rate),COLORS,NAMES):
                z=p[p.case==case].pivot(index="execution",columns="seed",values=key)
                a.fill_between(z.index,z.min(axis=1),z.max(axis=1),color=c,alpha=.08)
                a.plot(z,color=c,alpha=.3,lw=.6)
                a.plot(z.mean(axis=1),color=c,label=label,lw=1.8)
            for case,c in [("Hold","#223248"),("Cash","#8893a3")]:
                z=p[p.case==case]
                a.plot(z.execution,z[key],color=c,ls="--",lw=1.2,label=case)
            a.tick_params(axis="x",labelrotation=35)
            if not j: a.set_ylabel(["Net wealth (initial 1)","Drawdown"][i])
            if i: a.yaxis.set_major_formatter(PercentFormatter(1))
        axs[0,j].set_title("Inner rate "+rate)
    save(fig,"performance","SPY 2023–2025   |   Net of costs, individual seeds and means")
    fig,axs=plt.subplots(2,2,figsize=(11,7))
    for a,key,title in zip(axs.flat,["agreement","shared","persistence","margin"],
                 ["Realized agreement with CQL","Shared-state agreement with CQL",
                  "Both endpoints persist","Mean top-two Q gap across probes"]):
        for j,m in enumerate(METHODS):
            for i,rate in enumerate(RATES):
                case=m+"_"+rate
                y=(pairs[(pairs.a=="CQL")&(pairs.b==case)] if key in pairs else
                   scores[scores.case==case])[key]
                xx=i+(j-.5)*.23
                a.scatter(np.full(len(y),xx),y,s=20,alpha=.55,color=COLORS[j+1])
                a.plot([xx-.08,xx+.08],[y.mean()]*2,color=COLORS[j+1],lw=3,
                       label=NAMES[j+1] if i==0 else None)
        if key in scores: a.axhline(scores[scores.case=="CQL"][key].mean(),ls="--",color=COLORS[0])
        a.set_xticks(range(3),RATES)
        if key!="margin":a.yaxis.set_major_formatter(PercentFormatter(1))
        a.set_title(title)
    save(fig,"policy","Greedy decisions by inner rate   |   Dots show seeds")
    fig,axs=plt.subplots(3,3,figsize=(14,8),sharex=True,sharey=True)
    for j,rate in enumerate(RATES):
        for seed in range(3):
            a=axs[seed,j]
            for case,c,label in zip(cases(rate),COLORS,NAMES):
                z=p[(p.case==case)&(p.seed==seed)]
                a.step(z.execution,z.action,where="post",color=c,lw=.95,alpha=.75,label=label)
                for event,marker in [("entry","^"),("exit","v")]:
                    events=z[z.event==event]
                    a.scatter(events.execution,events.action,s=14,marker=marker,color=c)
            if seed==0:a.set_title("Inner rate "+rate)
            if j==0:a.set_ylabel(f"Seed {seed} target")
            a.set_yticks(np.arange(5)/4)
            a.tick_params(axis="x",labelrotation=35)
    save(fig,"trades","Executed targets   |   Triangles mark entries and exits")

    d=pd.read_csv(OUT/"conditional.csv")
    q=pd.read_csv(OUT/"probes.csv.gz")
    fig,axs=plt.subplots(2,3,figsize=(14,7),sharey="row")
    for j,rate in enumerate(RATES):
        for order,(case,c,label) in enumerate(zip(cases(rate)+["offline"],COLORS+["#6a7180"],
                                                  NAMES+["Training"])):
            sel=d[(d.case==case)&(d.current=="any")&(d.regime=="all")]
            shares=sel.groupby("target").share.mean()
            axs[0,j].bar(np.arange(5)+(order-1.5)*.21,shares,width=.2,color=c,label=label)
            if case!="offline":
                sub=q[q.case==case].groupby(["current","seed"]).spread.mean().unstack()
                axs[1,j].plot(range(5),sub.mean(axis=1),marker="o",color=c)
                axs[1,j].fill_between(range(5),sub.min(axis=1),sub.max(axis=1),color=c,alpha=.1)
        axs[0,j].set_title("Inner rate "+rate)
        axs[1,j].axhline(0,color="#576471",lw=.8)
        for i,label in enumerate(["Chosen target","Fixed starting exposure"]):
            axs[i,j].set_xticks(range(5),["0%","25%","50%","75%","100%"])
            axs[i,j].set_xlabel(label)
    axs[0,0].yaxis.set_major_formatter(PercentFormatter(1))
    axs[0,0].set_ylabel("Action share")
    axs[1,0].set_ylabel("Mean Q(full) − Q(cash)")
    save(fig,"positions","Action frequencies and counterfactual Q spreads")


if __name__=="__main__":
    training()
    if "--training-only" not in sys.argv:
        results()
