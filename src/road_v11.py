"""Fixed development comparisons, causal controls and retrospective diagnostics."""
import joblib
import numpy as np
import pandas as pd
import torch

from src import selection_v5 as v
from src.feedback_v8 import CACHE, SC
from src.gates_v11 import replay, circular_kalman, mixture
from src.gps_provenance import seconds
from src.imm_bayes_v9 import (load_imm_scenario, fit_beam_kernel, compute_imm_features,
                             build_gps_prior, _eval_set_utility)
from src.replication_v11 import OUT
from src.review_replay import ROOT

GRID = {"mixture": [1, 2, 3, 4], "kalman": [.25, 1., 4., 16.]}
P2 = ROOT/"results/phase2_v9"
LAGS = (1, 5, 24)
HORIZONS = ("short", "nominal", "clock")


def bearings(d, split):
    s = d["s"]
    path = (v.c.DEST if split == "train" else ROOT/"data/processed/locked_eval_v1") / f"{split}_{s}.npz"
    with np.load(path) as f:
        j = d["ix"] - 19
        pos = f["gps"][j]
        rows = f["rows"][j, -2:]
        targets = f["targets"][d["ix"]]
    df = pd.read_csv(ROOT/f"data/raw/scenario{s}/scenario{s}.csv",
                     usecols=["abs_index", "unit1_gps1", "unit2_gps1", "unit1_pwr1"])
    idx = pd.Index(df.abs_index)
    assert idx.is_unique
    gps_idx = idx.get_indexer(rows.ravel()).reshape(-1, 2)
    rf_idx = idx.get_indexer(targets)
    assert gps_idx.min() >= 0 and rf_idx.min() >= 0
    rf = seconds(df.unit1_pwr1)[rf_idx]
    dt = np.stack([seconds(df[f"unit{k}_gps1"])[gps_idx] for k in (1, 2)], 1)
    age = rf[:, None] - dt[:, :, 1]
    step = dt[:, :, 1] - dt[:, :, 0]
    assert age.min() > 0 and step.min() > 0
    pairs = pos[:, -2:, [0, 1, 3, 4]].reshape(-1, 2, 2, 2)
    origins = pairs[:, -1]
    diff = origins - pairs[:, 0]
    out = {"short": d["bearing"]}
    for name, scale in [("nominal", 12.), ("clock", (age/step)[..., None])]:
        est = origins + scale*diff
        rel = est[:, 0] - est[:, 1]
        out[name] = np.arctan2(rel[:, 0], rel[:, 1])
    return out, age


def order(heading, bearing, circular):
    grid = np.linspace(-np.pi, np.pi, 256)
    a = (heading - bearing + np.pi/4 + np.pi) % (2*np.pi) - np.pi
    error = np.abs(a[:, None]-grid)
    if circular:
        return np.minimum(error, 2*np.pi-error).astype("f")
    return error.argsort(1)[:, :5]


def metric(p, ids):
    assert ids.shape == (len(p), 5) and ids.min() >= 0 and ids.max() < 256
    assert (np.diff(np.sort(ids), axis=1) > 0).all()
    return p.max(1) - np.take_along_axis(p, ids, 1).max(1)


def stats(g):
    return dict(n=len(g), coverage=100*(g <= 3).mean(), loss=g.mean(dtype=float),
                severe=100*(g > 10).mean(), score=100*(g <= 3).mean()-2*g.mean(dtype=float))


def masks(d):
    best = d["p"].argmax(1)//64
    ix = d["ix"]
    change = (best[ix] != best[ix-1]) & ~np.isin(ix, d["starts"]+27)
    return dict(all=np.ones(len(ix), bool), slow=d["speed"] < .5,
                mid=(d["speed"] >= .5) & (d["speed"] < 3), moving=d["speed"] >= 3,
                crossing=d["change"], transition=change, other=~change)


def mechanism(d, lag, ac, ref, method):
    p = d["power"]
    panel = p.argmax(1)//64
    ga, gb = metric(p, ac), metric(p, ref)
    ha, hb = ga <= 3, gb <= 3
    pa = (ac//64 == panel[:, None]).any(1)
    pb = (ref//64 == panel[:, None]).any(1)
    for group, mask in masks(d).items():
        if not mask.any():
            continue
        win, lose = mask & ha & ~hb, mask & hb & ~ha
        yield dict(s=d["s"], lag=lag, method=method, group=group, n=mask.sum(),
                   wins=win.sum(), losses=lose.sum(), both=(mask & ha & hb).sum(),
                   neither=(mask & ~ha & ~hb).sum(),
                   ac_panel=(mask & pa).sum(), ref_panel=(mask & pb).sum(),
                   rescued_panel=(win & pa & ~pb).sum(), lost_panel=(lose & pb & ~pa).sum(),
                   both_panel_win=(win & pa & pb).sum(), both_panel_loss=(lose & pa & pb).sum(),
                   ac_loss=ga[mask].mean(dtype=float), ref_loss=gb[mask].mean(dtype=float))


def decomposition(p, ids, belief, k3, util):
    # Offline diagnostic. Each difference is signed, so the terms telescope.
    y = p.argmax(1)
    f = _eval_set_utility(belief, util, ids)
    true_m = util[y[:, None], ids].max(1)
    true_k = k3[y[:, None], ids].max(1)
    hit = (metric(p, ids) <= 3).astype(float)
    return dict(pred=f.mean(), belief=(true_m-f).mean(), mix=(true_k-true_m).mean(),
                residual=(hit-true_k).mean(), hit=hit.mean(),
                tv_onehot=(1-belief[np.arange(len(p)), y]).mean(),
                set_abs=np.abs(hit-true_k).mean())


def summarize_blocks(d, lag, name, g):
    for b in np.unique(d["b"]):
        yield dict(s=d["s"], block=b, lag=lag, method=name, **stats(g[d["b"] == b]))


def choose(rows):
    tab = pd.DataFrame(rows).groupby(["lag", "family", "config"], sort=False).score.mean()
    return {(lag, family): max(options, key=lambda val: tab.loc[lag, family, val])
            for lag in LAGS for family, options in GRID.items()}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    print("device", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    train = {s: load_imm_scenario(s, "train") for s in SC}
    beams = {s: fit_beam_kernel([train[j]["power"] for j in SC if j != s]) for s in SC}
    orders, shifts, table, clocks, comps, errors, search, blocks = {}, {}, [], [], [], [], [], []
    selected = {}
    for split in ("train", "test"):
        data = train if split == "train" else {s: load_imm_scenario(s, split) for s in SC}
        coords = {s: bearings(data[s], split) for s in SC}
        if split == "train":
            for s in SC:
                for h in HORIZONS:
                    order1 = order(train[s]["a"], coords[s][0][h], False)[:, 0]
                    dif = (order1 - train[s]["power"].argmax(1)+128)%256-128
                    orders[s, h] = dif[np.abs(dif)<5]
            for s in SC:
                for h in HORIZONS:
                    shifts[s, h] = -int(np.round(np.concatenate([orders[j,h] for j in SC if j != s]).mean()))
        for s, d in data.items():
            reg = joblib.load(v.CACHE / f"k64_s{s}.joblib")
            init = joblib.load(CACHE / f"fold{s}.joblib")[0]
            with np.load(CACHE/f"{split}_{s}.npz") as saved:
                guide = saved["menu_conditional_0"]
            k3, _, util = beams[s]
            heading, kap, _, base_dist = compute_imm_features(d, sigma_gps=.75, v_0=2.)
            bearings_s, age = coords[s]
            priors = {}
            for h in HORIZONS:
                dist = base_dist if h == "short" else order(heading, bearings_s[h], True)
                priors[h] = build_gps_prior(d, dist, kap, reg)
                picks = (order(d["a"], bearings_s[h], False)+shifts[s,h])%256
                clocks.append(dict(s=s, split=split, horizon=h, shift=shifts[s,h],
                                   median_age_rx=np.median(age[:,0]), median_age_tx=np.median(age[:,1]),
                                   **stats(metric(d["power"], picks))))
            menu, prior, spread = priors["short"]
            for lag in LAGS:
                print(split, s, lag, flush=True)
                args = (d, lag, init, util)
                variants = {}
                for name, h, gate in [("primary","short","gauss"), ("off","short","off"),
                                      ("normalized","short","normalized"), ("nominal","nominal","gauss"),
                                      ("clock","clock","gauss"), ("no_refine","short","gauss")]:
                    m, gps, sig = priors[h]
                    ids, b, eligible, changed = replay(*args, gps, sig, None if name=="no_refine" else m,
                        gate_mode="normalized" if gate=="normalized" else "gauss", use_gate=gate!="off")
                    if name=="primary":
                        errors.append(dict(split=split, s=s, lag=lag,
                                           **decomposition(d["power"], ids, b, k3, util)))
                    variants[name] = ids
                    table.append(dict(split=split,s=s,lag=lag,method=name,
                                      eligible=100*eligible.mean(),effective=100*changed.mean(),
                                      **stats(metric(d["power"], ids))))
                if lag==24:
                    np.testing.assert_array_equal(variants["primary"], variants["off"])
                for family, options in GRID.items():
                    for u in (options if split=="train" else [selected[lag,family]]):
                        ids = (mixture(d, lag, init, guide, u) if family=="mixture" else
                               circular_kalman(d, lag, init, prior, u, spread))
                        row = dict(split=split,s=s,lag=lag,family=family,config=u,
                                   **stats(metric(d["power"],ids)))
                        if split=="train":
                            search.append(row)
                        else:
                            variants[family] = ids
                if split=="test":
                    variants["fixed"] = mixture(d,lag,init,guide,3)
                    variants["conditional"] = guide
                    for name, ids in variants.items():
                        blocks.extend(summarize_blocks(d, lag, name, metric(d["power"],ids)))
                        if name in ("fixed","no_refine","off","conditional"):
                            comps.extend(mechanism(d, lag, variants["primary"],ids,name))
        if split=="train":
            selected = choose(search)
            print("Training choices", selected, flush=True)
            pd.DataFrame(search).to_csv(OUT/"tuning.csv", index=False)
            pd.DataFrame([dict(lag=k[0],family=k[1],config=u) for k,u in selected.items()]).to_csv(
                OUT/"choices.csv", index=False)
        for filename, values in [("variants",table), ("clocks",clocks), ("decomposition",errors),
                                 ("mechanism",comps), ("blocks",blocks)]:
            if values:
                pd.DataFrame(values).to_csv(OUT/f"{filename}.csv", index=False)
    print(pd.DataFrame(table).groupby(["split","lag","method"]).coverage.mean())


if __name__ == "__main__":
    run()
