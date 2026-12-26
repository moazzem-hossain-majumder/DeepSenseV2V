"""Regenerate review statistics from public aggregates without any road inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.imm_bayes_v9 import exact_block_signflip_stepdown, romano_wolf_stepdown

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/review_v11"
CUR = ROOT/"paper/deliverables/current"
LAGS = (1, 5, 24)
NEW = ("mixture", "kalman")
REFS = ("fixed", "conditional", "ekf", *NEW)


def read(name):
    return pd.read_csv(OUT/f"{name}.csv")


def aggregate():
    b = read("blocks")
    ext = pd.read_csv(ROOT/"results/phase2_v9/external_blocks.csv")
    ekf = ext[(ext.group == "all") & ext.method.str.startswith("ekf_rf_gps")].copy()
    ekf["lag"] = ekf.method.str[10:].astype(int)
    ekf["method"] = "ekf"
    b = pd.concat([b, ekf.rename(columns={"hit":"coverage"})[b.columns]])
    assert not b.duplicated(["s","block","lag","method"]).any()
    assert b.groupby(["s","block"]).n.nunique().eq(1).all()
    scores = ["coverage","loss","severe","score"]
    b[scores] = b[scores].mul(b.n, axis=0)
    a = b.groupby(["s","lag","method"])[["n",*scores]].sum()
    a[scores] = a[scores].div(a.n, axis=0)
    assert a.groupby(["lag","method"]).n.sum().eq(16796).all()
    rows = []
    for lag in LAGS:
        sub = a.xs(lag, level="lag")
        for method in REFS:
            diff = sub.xs("primary",level="method") - sub.xs(method,level="method")
            for s in [0, *diff.index]:
                rows.append(dict(lag=lag,method=method,omit=s,
                                 **diff.loc[diff.index!=s, scores].mean().to_dict()))
    return a.reset_index(), pd.DataFrame(rows)


def paired():
    b = read("blocks")
    x = b.pivot(index=["s","block","n"], columns=["lag","method"], values="coverage")
    keys = [(lag,m) for lag in LAGS for m in NEW]
    diff = np.column_stack([x[lag,"primary"] - x[lag,m] for lag,m in keys])
    assert diff.shape == (13,6) and np.isfinite(diff).all()
    rng = np.random.default_rng(117901)
    draws = np.zeros((4000,6))
    u = np.zeros_like(diff)
    n = x.index.get_level_values("n").to_numpy()
    for s in (36,37,38,39):
        i = np.flatnonzero(x.index.get_level_values("s") == s)
        u[i] = diff[i]*n[i,None]/n[i].sum()/4
        j = rng.choice(i, (len(draws),len(i)))
        draws += (diff[j]*n[j,None]).sum(1)/n[j].sum(1)[:,None]/4
    points = u.sum(0)
    p, low, high = romano_wolf_stepdown(points, draws)
    perm = exact_block_signflip_stepdown(u)
    return pd.DataFrame(dict(lag=[k[0] for k in keys], method=[k[1] for k in keys],
                             gain=points,low=low,high=high,rw=p,flip=perm))


def seeds():
    a = read("replication")
    assert a.groupby(["seed","blockage","stress","environment"]).size().eq(32).all()
    g = a.pivot_table(index="seed",columns=["blockage","stress"],values="gain")
    g.columns = ["clear","clear_err","blocked","blocked_err"]
    return g.join(a.groupby("seed")[["ac","hybrid","gain"]].mean()).join(
        a.pivot_table(index="seed",columns="environment",values="gain")).reset_index()


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.size":9, "pdf.fonttype":42})
    a = read("scenario").query("lag==24").pivot(index="s",columns="method",values="coverage")
    m = read("mechanism").query("lag==1 and method=='fixed'").groupby("group").sum(numeric_only=True)
    fig, (ax,bx) = plt.subplots(1,2,figsize=(7,2.35), layout="constrained")
    teal, red = "#006960", "#aa421d"
    for axis in (ax,bx):
        axis.spines[["right","top","left"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dfdfdf", lw=.6)
        axis.tick_params(axis="y",length=0)
    y = np.arange(4)[::-1]
    ax.axvline(0,c="#293951",lw=.8)
    for d,ref,label,c,marker in ((.11,"conditional","GPS",teal,"o"),(-.11,"ekf","EKF",red,"s")):
        ax.scatter(a.primary-a[ref],y+d,label=label,c=c,marker=marker,s=24)
    ax.set(yticks=y,yticklabels=a.index,xlabel="Coverage gain (pp)",ylim=(-.5,3.6),
           title="(a) 24 slots by scenario")
    ax.legend(frameon=False,ncol=2,loc="upper right",handletextpad=.2,columnspacing=.6)
    g = m.loc[["slow","mid","moving","transition"]]
    bx.barh(y+.16,g.wins,height=.3,color=teal,label="Win")
    bx.barh(y-.16,g.losses,height=.3,color=red,label="Loss")
    bx.set(yticks=y,yticklabels=["Slow","Mid","Moving","Panel change"],xlabel="Discordant rows",
           title="(b) One slot vs. fixed mix")
    bx.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    bx.legend(frameon=False,loc="lower right",handlelength=.9)
    fig.savefig(CUR/"fig2_robustness.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    scenario, influence = aggregate()
    for name,df in [("scenario",scenario),("influence",influence),("paired",paired()),("seeds",seeds())]:
        df.to_csv(OUT/f"{name}.csv",index=False)
    plot()
