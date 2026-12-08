"""Full-codebook conditional sensitivity from validation-only recording-block counts.

Run from any directory: python results/statistical_audit/robustness.py
Requires numpy, pandas and matplotlib. No model fitting or raw-data access.
"""
from pathlib import Path
from itertools import product
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
METRICS = ["hit", "success", "alternative", "regret", "top1_loss_db"]
SCENARIOS = [36, 37, 38, 39]


def read_block_effects():
    source = RESULTS / "swin_comparison_v1/stage299/block_summary.csv"
    rows = pd.read_csv(source)
    keys = ["scenario", "block_key", "seed"]
    assert not rows.duplicated(keys + ["split", "arm"]).any()
    assert (rows.groupby(keys).size() == 6).all()
    assert (rows.groupby(keys[:2]).n.nunique() == 1).all()
    assert np.array_equal(rows.hit + rows.alternative, rows.success)
    parts = []
    for split in ["pooled", "transfer"]:
        arms = {arm: group.set_index(keys).sort_index() for arm, group in rows[rows.split.eq(split)].groupby("arm")}
        for reference in ["gps", "geometry"]:
            a, b = arms["rgb"], arms[reference]
            assert a.index.equals(b.index) and a.n.equals(b.n)
            d = (a[METRICS] - b[METRICS]).div(a.n, axis=0)
            d[METRICS[:3]] *= 100
            parts.append(d.assign(n=a.n, contrast=f"{split}_rgb_minus_{reference}").reset_index())
    out = pd.concat(parts, ignore_index=True)
    a, b = [out[out.contrast.eq(split + "_rgb_minus_gps")].set_index(keys) for split in ["pooled","transfer"]]
    delta = (a[METRICS] - b[METRICS]).assign(n=a.n, contrast="pooled_minus_transfer_gain")
    return pd.concat([out, delta.reset_index()], ignore_index=True)


def estimates(blocks):
    """Window-weighted inside a scenario; equal weights across scenarios."""
    sums = blocks[METRICS].mul(blocks.n, axis=0).groupby(blocks.scenario).sum()
    return sums.div(blocks.groupby("scenario").n.sum(), axis=0)


def audit():
    effects = read_block_effects()
    effects.to_csv(OUT / "per_block_seed.csv", index=False)
    units = effects.groupby(["contrast","scenario","block_key"], as_index=False)[["n", *METRICS]].mean()
    units.to_csv(OUT / "per_block.csv", index=False)
    rng = np.random.default_rng(218)
    scenarios, deletions, seeds, sign_tests, all_draws = [], [], [], [], []
    for contrast, b in units.groupby("contrast",sort=True):
        assert b.n.sum() == 16643 and len(b)==11
        assert list(b.groupby("scenario").size()) == [3,3,3,2]
        within = estimates(b)
        for scenario in SCENARIOS:
            scenarios.append(dict(contrast=contrast,scenario=scenario,**within.loc[scenario]))
            deletions.append(dict(contrast=contrast,deleted=f"S{scenario}",**within.drop(scenario).mean()))
        for block in b.block_key:
            deletions.append(dict(contrast=contrast,deleted=block,**estimates(b[b.block_key.ne(block)]).mean()))
        for seed, part in effects[effects.contrast.eq(contrast)].groupby("seed"):
            seeds.append(dict(contrast=contrast,seed=seed,**estimates(part).mean()))

        weights = b.n / b.groupby("scenario").n.transform("sum") / len(SCENARIOS)
        contributions = b[METRICS].mul(weights, axis=0).to_numpy()
        # Shared signs preserve dependence between endpoints; exact enumeration
        # refers only to this artificial symmetry reference, not randomization.
        signs = np.array(list(product([-1,1],repeat=len(b))))
        draws = signs @ contributions
        observed = contributions.sum(axis=0)
        for j, metric in enumerate(METRICS):
            sign_tests.append(dict(contrast=contrast,metric=metric,effect=observed[j],
                reference_tail=np.mean(abs(draws[:,j]) >= abs(observed[j])-1e-10)))
        # Recreate original paired, stratified, ratio-of-sums resampling.
        rng = np.random.default_rng(218)
        simulated = np.zeros((4000,len(METRICS)))
        for sc, part in b.groupby("scenario",sort=True):
            n=part.n.to_numpy()
            ix=rng.integers(len(part),size=(4000,len(part)))
            simulated+=(part[METRICS].to_numpy()*n[:,None])[ix].sum(axis=1)/n[ix].sum(axis=1)[:,None]/4
        for j, metric in enumerate(METRICS):
            lo,hi=np.quantile(simulated[:,j],[.025,.975])
            all_draws.append(dict(contrast=contrast,metric=metric,lower=lo,upper=hi))
    for name,records in [("per_scenario",scenarios),("leave_out",deletions),("per_seed",seeds),("conditional_intervals",all_draws)]:
        pd.DataFrame(records).to_csv(OUT/f"{name}.csv",index=False)
    tests=pd.DataFrame(sign_tests)
    ranked=tests.reference_tail.sort_values()
    tests["holm_reference_tail"]=np.minimum(1,np.maximum.accumulate(ranked.to_numpy()*np.arange(len(ranked),0,-1)))
    tests.loc[ranked.index,"holm_reference_tail"]=np.minimum(1,np.maximum.accumulate(ranked.to_numpy()*np.arange(len(ranked),0,-1)))
    tests.to_csv(OUT/"sign_symmetry_sensitivity.csv",index=False)

    saved=json.loads((RESULTS/"swin_comparison_v1/stage299/contrasts.json").read_text())
    for record in saved:
        key="pooled_minus_transfer_gain" if record["split"]=="pooled_minus_transfer" else f"{record['split']}_rgb_minus_{record['comparator']}"
        row=tests[tests.contrast.eq(key)&tests.metric.eq(record["metric"])].iloc[0]
        interval=next(r for r in all_draws if r["contrast"]==key and r["metric"]==record["metric"])
        np.testing.assert_allclose([row.effect,interval["lower"],interval["upper"]],[record["difference"],*record["interval"]],atol=1e-5)

    source=json.loads((RESULTS/"scenario39_contributions_v1/evidence.json").read_text())
    exclusions=[]
    for omitted in [(50,), (51,), (50,51)]:
        rows=[r for r in source["sequence"] if int(r["group"]) in omitted]
        remaining=source["windows"]-sum(r["windows"] for r in rows)
        diff=(source["contrast_pp"]-sum(r["contribution_pp"] for r in rows))*source["windows"]/remaining
        exclusions.append(dict(architecture="K20 constrained",omitted=str(omitted),scenario39_contrast=diff))
    pd.DataFrame(exclusions).to_csv(OUT/"sequence_sensitivity.csv",index=False)
    return pd.DataFrame(scenarios), pd.DataFrame(deletions), pd.DataFrame(seeds),tests


def plot(scenarios, deletions):
    fig,axes=plt.subplots(1,2,figsize=(9,3.25),layout="constrained",sharex=True)
    subset=scenarios[scenarios.contrast.eq("transfer_rgb_minus_gps")]
    omission=deletions[deletions.contrast.eq("transfer_rgb_minus_gps") & deletions.deleted.str.startswith("S")]
    for ax,df,group,title in zip(axes,[subset,omission],["scenario","deleted"],["Within each excluded scenario","Macro mean after omitting a scenario"]):
        for i,(metric,label,marker) in enumerate([("hit","Exact hit","o"),("success","Within 3 dB","s"),("alternative","Alternative only","^")]):
            ax.scatter(df[metric],np.arange(4)+(i-1)*.15,label=label,marker=marker)
        ax.axvline(0,color="gray",ls=":")
        ax.set(yticks=range(4),yticklabels=df[group],title=title,xlabel="RGB minus GPS (percentage points)")
        ax.invert_yaxis()
    axes[0].legend(loc="upper center",bbox_to_anchor=(.95,-.25),ncol=3,frameon=False)
    fig.savefig(OUT/"scenario_sensitivity.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    scenarios,deletions,seeds,tests=audit()
    plot(scenarios,deletions)
    print("Reproduced all 20 stored full-codebook contrasts and 95% block intervals.")
    for contrast,metric in [("transfer_rgb_minus_gps","alternative"),("pooled_minus_transfer_gain","success"),("transfer_rgb_minus_geometry","success")]:
        sub=deletions[deletions.contrast.eq(contrast)]
        for what,vals in [("scenario",sub[sub.deleted.str.startswith("S")]),("block",sub[sub.deleted.str.contains(":")]),("seed",seeds[seeds.contrast.eq(contrast)])]:
            print(contrast, metric,what,vals[metric].min(),vals[metric].max())
