"""Read-only policy audit. Run with python -B policy_audit.py from the project root."""
from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
import torch
from torch import nn
from matplotlib.figure import Figure

import experiment
import five_runs
from src import market, five
from src.learning import Learner
from visualize import path_frame

OUT = Path("artifacts/policy_audit")
METHODS = ["CQL","ADS","Regime_ADS"]
TITLES = ["CQL","Simplified ADS","Regime-aware ADS"]
REG = ["bear","sideways","bull"]
GRIDS = {2:"spy",5:"five"}
KEYS = ["grid","method","seed"]


def close(x,y,atol=1e-10):
    np.testing.assert_allclose(x,y,rtol=0,atol=atol)


def features():
    p = market.snapshot()
    # Independently rebuild the observations from trailing close arrays.
    c = p.Close.to_numpy()
    ret = c[1:]/c[:-1]-1
    x = np.column_stack([c[60:]/c[60-k:len(c)-k]-1 for k in (1,5,20,60)] +
                        [np.lib.stride_tricks.sliding_window_view(ret,20)[40:].std(axis=1,ddof=1)])
    f = pd.DataFrame(x,index=p.index[60:],columns=market.FEATURES)
    train = f.loc[:"2018"]
    scaler = json.loads(Path("data/scaler.json").read_text())
    for key in ("mean","std"):
        close(getattr(train,key)(),[scaler[key][col] for col in f.columns])
    z = (f-train.mean())/train.std()
    px = p.loc["2023":"2025"]
    ix = px.index[:-1]
    labels = np.where(f.loc[ix,"r60"]>.05,"bull",np.where(f.loc[ix,"r60"]<-.05,"bear","sideways"))
    return px,z,labels


def ledger(px,df,expected):
    """Reconstruct fills using dollar balances. Also infer targets from next exposures."""
    assert df.decision.tolist()==px.index[:-1].strftime("%Y-%m-%d").tolist()
    assert df.execution.tolist()==px.index[1:].strftime("%Y-%m-%d").tolist()
    cash,shares = 1.,0.
    rows = []
    for a,prev,t in zip(expected,px.Close,px.iloc[1:].itertuples()):
        nav = cash + shares*prev
        old = shares*prev/nav
        value = shares*t.Open
        opening = cash+value
        pre = value/opening
        trade = abs(opening*a-value)
        after = opening-.001*trade
        cash, shares = (1-a)*after, a*after/t.Open
        end = shares*t.Close+cash
        event = ("entry" if value==0 and a>0 else "exit" if value>0 and a==0
                 else "rebalance" if trade/opening>1e-10 else "none")
        rows.append((old,pre,trade/opening,shares*t.Close/end,end/nav-1,end,event))
    ref = pd.DataFrame(rows,columns=["old","pre","turnover","end","net","nav","event"])
    for name in ref.columns[:-1]:
        if name in df:
            close(ref[name],df[name])
    # Invert end-of-day drift to recover the executed open target. Binary final
    # row has no following observation, so also check recorded trade size and NAV.
    next_old = df.old.shift(-1)
    end = df.end if "end" in df else next_old.fillna(df.action.iloc[-1])
    if "end" in df:
        close(end[:-1],next_old[:-1])
    day = (px.Close/px.Open).to_numpy()[1:]
    inferred = end/(end+(1-end)*day)
    if "end" not in df:
        inferred.iloc[-1] = abs(df.old.iloc[-1]-df.turnover.iloc[-1])
    close(inferred,expected)
    return ref,inferred


def offline(k,z):
    path = "data/offline.npz" if k==2 else "data/offline_five.npz"
    d = np.load(path)
    grid = np.linspace(0,1,k)
    n = len(d["date"])//20*20
    old,ids = d["state"][:n,:,-1],d["action"][:n]
    close(d["state"][1:n],d["successor"][:n-1])
    close(d["state"][:n,:,:5],np.repeat(z.loc[d["date"][:n]].values[:,None,:],4,axis=1),2e-6)
    near = np.abs(old[...,None]-grid).argmin(axis=-1)
    previous = np.vstack([np.zeros(4,int),ids[:-1]])
    assert np.array_equal(near,previous)
    rows,stats = [],[]
    for j,policy in enumerate([*d["trajectory"],"pooled"]):
        sl = slice(None) if j==4 else slice(j,j+1)
        a,b,pos = ids[:,sl],near[:,sl],old[:,sl]
        stats.append(dict(grid=k,policy=policy,rows=a.size,repeat_count=int((a[1:]==a[:-1]).sum()),
                          pairs=a[1:].size,repeat_rate=(a[1:]==a[:-1]).mean(),
                          same_bucket=(a==b).mean(),exact_hold=np.isclose(grid[a],pos,atol=1e-8,rtol=0).mean(),
                          mean_abs_gap=np.abs(grid[a]-pos).mean()))
        for kind,left,right in [("close_to_target",b,a),("target_to_target",a[:-1],a[1:]),
                               ("close_to_next_close",b,np.abs(d["successor"][:n,sl,-1,None]-grid).argmin(-1))]:
            for u,v in itertools.product(range(k),repeat=2):
                total = int((left==u).sum())
                count = int(((left==u)&(right==v)).sum())
                rows.append((k,policy,kind,grid[u],grid[v],count,total,count/total if total else np.nan))
    return rows,stats


class Scripted(nn.Module):
    """Programmed score vectors to exercise every ordered switch, without learning."""
    def __init__(self,k,ids):
        super().__init__()
        self.q = torch.eye(k)[ids]
        self.index = 0
        self.inputs = []

    def forward(self,x):
        self.inputs.append(x.numpy().copy())
        if x.ndim==3:
            return self.q[:,None,:].expand(-1,2,-1)
        self.index += 1
        return self.q[self.index-1]


def replay(net,k,data):
    if k==2:
        return experiment.evaluate(net,data)
    agent = Learner.__new__(Learner)
    agent.net = net
    return five_runs.evaluate(agent,data)


def forced(k,data,px,x):
    ids = np.resize(np.array(list(itertools.product(range(k),repeat=2))).flatten(),len(x))
    assert len(set(zip(ids[:-1],ids[1:])))==k*k
    net = Scripted(k,ids)
    df = replay(net,k,data)
    close(df.action,ids/(k-1))
    if k==5:
        close(np.stack(net.inputs),np.column_stack([x,df.old]),2e-6)
    df[["decision","execution"]] = df[["decision","execution"]].astype(str)
    ref,_ = ledger(px,df,df.action)
    file=OUT/f"scripted{k}.csv"
    df.to_csv(file,index=False)
    event=path_frame(file,market.features(market.snapshot()),.001).event
    np.testing.assert_array_equal(event,ref.event)
    return dict(grid=k,pairs=k*k,days=len(x),**event.value_counts().to_dict())


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    px,z,labels = features()
    dates=px.index[:-1]
    x=z.loc[dates].values
    n=len(x)
    matrices,stats,checks,paths,profiles,allq=[],[],[],[],[],[]
    for k,root in GRIDS.items():
        grid=np.linspace(0,1,k)
        folder=Path("artifacts")/root
        lock=json.loads((folder/"freeze.json").read_text())
        assert all(market.digest(p)==v for p,v in lock.get("hashes",lock.get("sha256")).items())
        rows,st=offline(k,z)
        matrices.extend(rows)
        stats.extend(st)
        data = experiment.evaluation_data("2023","2025") if k==2 else five.market("2023","2025")
        if k==2:
            for i in range(2):
                close(data[1][:,i,:5],x,2e-6)
                close(data[1][:,i,5],i)
        else:
            close(data[1][:-1],x)
        checks.append(forced(k,data,px,x))
        for method,seed in itertools.product(METHODS,range(3)):
            key = dict(grid=k,method=method,seed=seed)
            net=nn.Sequential(nn.Linear(6,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,k))
            net.load_state_dict(torch.load(folder/"main"/str(seed)/f"{method}.pt",map_location="cpu",weights_only=True))
            net.eval()
            file=folder/"test"/f"{method}_{seed}.csv"
            df=pd.read_csv(file)
            np.testing.assert_array_equal(df.regime,labels)
            inputs=[]
            hook=net.register_forward_pre_hook(lambda _,args: inputs.append(args[0].numpy().copy()))
            again=replay(net,k,data)
            hook.remove()
            if k==5:
                close(np.stack(inputs),np.column_stack([x,df.old]),2e-6)
                close(df.id,df.action*(k-1))
            else:
                assert len(inputs)==1 and inputs[0].shape==(n,2,6)
            for col in ["action","old","nav","net","turnover"]:
                close(df[col],again[col])
            states=np.concatenate([np.repeat(x[:,None,:],k,axis=1),np.broadcast_to(grid[None,:,None],(n,k,1))],axis=2)
            q=net(torch.tensor(states,dtype=torch.float32)).numpy()
            assert np.isfinite(q).all()
            chosen=grid[np.argmax(q,axis=2)]
            margins=np.diff(np.sort(q,axis=2)[:,:,-2:],axis=2).squeeze(-1)
            actual_q=net(torch.tensor(np.column_stack([x,df.old]),dtype=torch.float32)).numpy()
            selected=grid[actual_q.argmax(axis=1)]
            close(selected,df.action)
            ref,executed=ledger(px,df,selected)
            recorded=path_frame(file,market.features(market.snapshot()),.001)
            np.testing.assert_array_equal(recorded.event,ref.event)
            chart="binary" if k==2 else "five"
            plotted=pd.read_csv(f"visualizations/{chart}_trades_s{seed}.csv")
            np.testing.assert_array_equal(plotted.loc[plotted.method==method,"event"],ref.event)
            paths.append(df.assign(**key,selected=selected,executed=executed,event=ref.event,
                                   nav_error=(ref.nav-df.nav).abs(),matched=np.isclose(selected,executed)))
            flat=pd.DataFrame(q.reshape(-1,k),columns=[f"q{i}" for i in range(k)])
            allq.append(flat.assign(**key,decision=np.repeat(df.decision.to_numpy(),k),
                       regime=np.repeat(labels,k),position=np.tile(grid,n),
                       chosen=chosen.ravel(),margin=margins.ravel()))
            tab=pd.DataFrame(dict(**key,decision=df.decision,regime=labels,
                 sensitive=chosen.max(1)!=chosen.min(1),span=chosen.max(1)-chosen.min(1),
                 both_stay=(chosen[:,0]==0)&(chosen[:,-1]==1),
                 leave_cash=chosen[:,0]!=0,leave_invested=chosen[:,-1]!=1,
                 repeat_share=(chosen==grid).mean(1),
                 cash_spread=q[:,0,-1]-q[:,0,0],invested_spread=q[:,-1,-1]-q[:,-1,0]))
            profiles.append(tab)
    pd.DataFrame(matrices,columns=["grid","policy","kind","from_weight","to_weight","count","total","prob"]).to_csv(OUT/"offline_matrices.csv",index=False)
    pd.DataFrame(stats).to_csv(OUT/"offline_persistence.csv",index=False)
    pd.DataFrame(checks).fillna(0).astype(int).to_csv(OUT/"forced_switches.csv",index=False)
    actual=pd.concat(paths,ignore_index=True)
    daily=pd.concat(profiles,ignore_index=True)
    actual.to_csv(OUT/"execution.csv",index=False)
    actual[actual.event!="none"].to_csv(OUT/"events.csv",index=False)
    daily.to_csv(OUT/"daily_dependence.csv",index=False)
    for k in GRIDS:
        qrows=pd.concat([t for t in allq if t.grid.iloc[0]==k],ignore_index=True)
        qrows.to_csv(OUT/f"q{k}.csv",index=False)
    measures=["sensitive","span","both_stay","leave_cash","leave_invested","repeat_share","cash_spread","invested_spread"]
    tab=pd.concat([daily,daily.assign(regime="all")]).groupby(KEYS+["regime"])[measures].mean().reset_index()
    tab.to_csv(OUT/"dependence.csv",index=False)
    results=[]
    for key,df in actual.groupby(KEYS):
        events=df[df.event!="none"]
        results.append((*key,len(df),df.matched.sum(),*(int((df.event==s).sum()) for s in ["entry","exit","rebalance"]),
                        int((df.action>0).sum()),",".join(events.execution),df.nav_error.max()))
    summary=pd.DataFrame(results,columns=KEYS+["days","matched","entries","exits","rebalances","long_days","trade_dates","max_nav_error"])
    summary.to_csv(OUT/"counts.csv",index=False)
    print(summary.to_string(index=False))
    print(pd.DataFrame(checks))
    print(pd.DataFrame(stats).round(5).to_string(index=False))
    print(tab.groupby(["grid","regime"])[measures].mean().round(5).to_string())
    for k in GRIDS:
        qrows=pd.read_csv(OUT/f"q{k}.csv")
        print(pd.crosstab(qrows.position,qrows.chosen))
        print("smallest margin",qrows.margin.min())
    print(tab[tab.regime=="all"][KEYS+["both_stay","leave_cash","leave_invested"]].round(5).to_string(index=False))


def figures():
    out=OUT
    data=pd.read_csv(out/"offline_matrices.csv")
    data=data[(data.policy=="pooled")&(data.kind=="close_to_target")]
    ink="#17314a"
    palettes=["Blues","BuGn"]
    fig=Figure(figsize=(11,8.4))
    axes=fig.subplots(2,2)
    fig.subplots_adjust(left=.11,right=.97,top=.86,bottom=.12,wspace=.22,hspace=.49)
    fig.text(.05,.945,"Which target follows each starting position?",fontsize=19,weight="bold",color=ink)
    fig.text(.05,.905,"Row shares   /   Training pool at left, fixed-feature test probes at right. Darker cells mean more frequent choices.",fontsize=10,color=ink)
    fig.text(.05,.032,"Training rows use the nearest weight after price drift. Test rows use exact weights on the same 751 dates for nine policies per grid.",fontsize=9,color=ink)
    outcomes=[]
    qfig=Figure(figsize=(12,6.8))
    qa=qfig.subplots(2,2,sharex=True,sharey=True)
    qfig.subplots_adjust(left=.09,right=.97,top=.79,bottom=.15,hspace=.34,wspace=.12)
    qfig.text(.05,.93,"Current exposure reverses the ranking of cash and SPY",fontsize=18,weight="bold",color=ink)
    qfig.text(.05,.88,"Q(100%) minus Q(0%)   /   Mean across nine checkpoints on each date. Shading spans the checkpoint range.",color=ink)
    qfig.text(.05,.03,"Same market inputs in both columns. Positive scores favor SPY over cash. In the five-target model, intermediate actions also compete.",fontsize=9,color=ink)
    for i,k in enumerate([2,5]):
        q=pd.read_csv(out/f"q{k}.csv",parse_dates=["decision"])
        g=np.linspace(0,1,k)
        for reg in ["all",*REG]:
            section=q if reg=="all" else q[q.regime==reg]
            for (m,s),v in section.groupby(["method","seed"]):
                for pos in g:
                    y=v[v.position==pos].chosen
                    for a in g:
                        outcomes.append((k,reg,m,s,pos,a,int((y==a).sum()),len(y),(y==a).mean()))
        base=data[data.grid==k].pivot(index="from_weight",columns="to_weight",values="prob")
        counts=pd.crosstab(q.position,q.chosen).reindex(index=g,columns=g,fill_value=0)
        for j,mat in enumerate([base,counts.div(counts.sum(axis=1),axis=0)]):
            ax=axes[i,j]
            ax.imshow(mat,aspect="auto",vmin=0,vmax=1,cmap=palettes[j])
            labels=[f"{p:.0%}" for p in g]
            ax.set_xticks(range(k),labels)
            ax.set_yticks(range(k),labels)
            ax.set_title(f"{k} targets   /   "+["Offline behaviors","Counterfactual policies"][j],weight="bold",color=ink,pad=9)
            ax.set_xlabel("Target at next open")
            if j==0:
                ax.set_ylabel("Current exposure")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            for (r,c),val in np.ndenumerate(mat.values):
                ax.text(c,r,f"{val:.2%}" if val else "0",ha="center",va="center",fontsize=10,
                        color="white" if val>.55 else ink)
        q["gap"]=q[f"q{k-1}"]-q.q0
        for j in range(2):
            ax=qa[i,j]
            agg=q[q.position==j].groupby("decision").gap.agg(["min","mean","max"])
            color=["#b44a19","#087c70"][j]
            ax.fill_between(agg.index,agg["min"],agg["max"],color=color,alpha=.2)
            ax.plot(agg.index,agg["mean"],lw=1,color=color)
            ax.axhline(0,color=ink,lw=.9,ls="--")
            ax.set_title(f"{k} targets   /   "+["Starting in cash","Starting fully invested"][j],color=ink,weight="bold")
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.15)
            ticks=pd.date_range("2023-01-01","2025-12-31",freq="6MS")
            ax.set_xticks(ticks,ticks.strftime("%b %Y"),fontsize=9)
            if not j:
                ax.set_ylabel("Q spread")
    pd.DataFrame(outcomes,columns=["grid","regime","method","seed","position","target","count","total","share"]).to_csv(out/"counterfactual_matrix.csv",index=False)
    dep=pd.read_csv(out/"daily_dependence.csv")
    rf=Figure(figsize=(11.5,5.9))
    a=rf.subplots(1,2)
    rf.subplots_adjust(top=.76,bottom=.17,left=.16,right=.97,wspace=.16)
    rf.text(.05,.92,"How often do both starting positions persist?",fontsize=18,color=ink,weight="bold")
    rf.text(.05,.85,"Same checkpoint and date   /   0% stays at 0% AND 100% stays at 100%. Each method pools three seeds.",color=ink)
    rf.text(.05,.045,"Percent of date–seed pairs. Colors span 85% to 100% to show differences. Counts in parentheses are unique market dates.",color=ink,fontsize=9)
    for i,k in enumerate([2,5]):
        sub=dep[dep.grid==k]
        table=sub.groupby(["method","regime"]).both_stay.mean().unstack().loc[METHODS,REG]
        ax=a[i]
        ax.imshow(table.values,aspect="auto",vmin=.85,vmax=1,cmap="Blues")
        for (r,c),v in np.ndenumerate(table.values):
            ax.text(c,r,f"{v:.2%}",ha="center",va="center",color="white" if v>.93 else ink,weight="bold",fontsize=12)
        ax.set_xticks(range(3),[f"{reg.title()} ({sub[sub.regime==reg].decision.nunique()})" for reg in REG])
        ax.set_yticks(range(3),TITLES if i==0 else [""]*3)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.set_title(f"{k} targets",weight="bold",color=ink,pad=12)
    for name,f in [("positions",fig),("spreads",qfig),("regimes",rf)]:
        for ext in ("png","pdf"):
            f.savefig(out/f"{name}.{ext}",dpi=150)


if __name__=="__main__":
    run()
    figures()
