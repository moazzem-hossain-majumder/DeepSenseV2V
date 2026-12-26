"""Public evidence to typeset rows. Requires only pandas."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/review_v11"


def read(name):
    return pd.read_csv(OUT/f"{name}.csv")


def tables():
    out = {}
    a = read("scenario").groupby(["lag","method"]).mean(numeric_only=True)
    v = read("variants").query("split=='test'").groupby(["lag","method"]).mean(numeric_only=True)
    rows, gates = [], []
    names = {"primary":"AC-Bayes","mixture":"Tuned mix","kalman":"Rate filter","conditional":"GPS",
             "fixed":"Fixed mix","ekf":"EKF"}
    c = read("choices").set_index(["lag","family"]).config
    for lag in (1,5,24):
        for method in ("primary","mixture","kalman"):
            r = a.loc[lag,method]
            param = "---" if method=="primary" else f"{c.loc[lag,method]:g}"
            rows.append([lag,names[method],param,f"{r.coverage:.2f}",f"{r.loss:.3f}",f"{r.severe:.2f}",f"{r.score:.2f}"])
        g = v.loc[lag,"primary"]
        gates.append([lag, f"{g.eligible:.2f}", f"{g.effective:.2f}"]+
                     [f"{v.loc[lag,m].coverage:.2f}" for m in
                      ("primary","off","normalized","no_refine","nominal","clock")])
    out["controls"] = rows
    out["gates"] = gates
    out["influence"] = [[lag,names[m],*(f"{z:+.3f}" for z in r)] for (lag,m),r in
                        read("influence").pivot(index=["lag","method"],columns="omit",values="coverage").iterrows()]
    out["six"] = [[r.lag,names[r.method],f"{r.gain:+.2f}",f"$[{r.low:+.2f},{r.high:+.2f}]$",
                   f"{r.rw:.4f}",f"{r.flip:.4f}"] for r in read("paired").itertuples()]
    d = read("decomposition").query("split=='test'").groupby("lag").mean(numeric_only=True)
    out["errors"] = [[lag,*(f"{100*r[k]:.2f}" for k in ("pred","belief","mix","residual","hit","set_abs"))]
                     for lag,r in d.iterrows()]
    events = read("mechanism").groupby(["lag","method","group"]).sum(numeric_only=True)
    out["events"] = []
    for lag in (1,5,24):
        for m,group in ([("fixed",g) for g in ("slow","mid","moving","crossing","transition","all")]
                        +[("off","all"),("no_refine","all")]):
            r = events.loc[lag,m,group]
            key = group if m=="fixed" else {"off":"No gate","no_refine":"Greedy"}[m]
            out["events"].append([lag,key,*(int(r[k]) for k in
                ("n","wins","losses","rescued_panel","lost_panel","both_panel_win","both_panel_loss"))])
    out["seeds"] = [[r.seed,*(f"{z:.2f}" for z in r[1:])] for r in read("seeds").itertuples(index=False)]
    df = read("replication").pivot_table(index=["seed","environment"],columns=["blockage","stress"],values="gain")
    out["env"] = [[seed,env,*(f"{z:.2f}" for z in vals)] for (seed,env),vals in df.iterrows()]
    return {k:"\n".join(" & ".join(map(str,row))+r" \\" for row in rows) for k,rows in out.items()}


def verify(main,supp):
    for name,body in tables().items():
        tex = main if name=="controls" else supp
        label = r"\label{tab:vxi_"+name+"}"
        assert tex.count(label)==1 and tex.split(label)[1].split(r"\bottomrule")[0].split(
            r"\midrule")[-1].strip()==body, name
