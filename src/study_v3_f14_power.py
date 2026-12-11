"""Family 14: Joint Continuous dB + 3 dB Factorized Slot-Risk Synthesis (Power-Aware upgrade to F11)."""
import json
from itertools import combinations
from pathlib import Path
import time
import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from src.beyond64 import c, features as features_b64
from src.study_v2_common import (
    ROOT,
    SEEDS,
    atomic_joblib_dump,
    atomic_write_text,
    build_crossfit_cache,
    evaluate_multiseed_picks,
    load_primary_ref_picks,
    load_val_bundle,
    passes_operational_rule,
    study_sources,
    update_status,
)
from src.study_v2_families import choose_from_scores, mine_anchors, scenario_weights
from src.study_v3_f11 import (
    OUT as F11_OUT,
    f11_build_action_sets,
    f11_candidates,
    score_action_matrix,
)

OUT = ROOT / "results/study_v3/f14_power_aware_f11"
PROTOCOL_V3 = ROOT / "paper/STUDY_V3_GPU_SYNTHESIS.md"
CAP_DB = 15.0

CONFIGS = [
    ("joint_w35_ex15", 0.35, 1.5, "excl", 0.15, 0.005),
    ("joint_w50_ex15", 0.50, 1.5, "excl", 0.15, 0.005),
    ("joint_w65_ex15", 0.65, 1.5, "excl", 0.15, 0.005),
    ("joint_w50_dbgate15", 0.50, 1.5, "db", 1.5, 0.005),
    ("joint_w50_dbgate20", 0.50, 2.0, "db", 2.0, 0.005),
    ("pure_db_lam15_dbgate15", 1.00, 1.5, "db", 1.5, 0.005),
]


def f14_db_targets(p, order, base, anchors):
    """Compute continuous capped (15 dB) slot dB loss (5), candidate dB rescue (45), and K64 dB gap (1)."""
    n = len(p)
    r1 = np.arange(n)
    pmax = p.max(1)
    base_vals = p[r1[:, None], base]
    gap_base = np.clip(pmax - base_vals.max(1), 0.0, CAP_DB)

    slot_loss_db = np.zeros((n, 5), dtype=np.float32)
    for k in range(5):
        other4 = np.delete(base_vals, k, axis=1).max(1)
        gap_drop = np.clip(pmax - other4, 0.0, CAP_DB)
        slot_loss_db[:, k] = np.maximum(0.0, gap_drop - gap_base)

    allowed = np.ones((n, 256), dtype=bool)
    np.put_along_axis(allowed, order, False, axis=1)
    singles, pairs = f11_candidates(order, anchors)

    resc_cols = []
    for bm in singles:
        ok = allowed[r1, bm]
        gap_c = np.clip(pmax - p[r1, bm], 0.0, CAP_DB)
        resc_cols.append(np.where(ok, np.maximum(0.0, gap_base - gap_c), 0.0))
    for b1, b2 in pairs:
        ok = allowed[r1, b1] & allowed[r1, b2] & (b1 != b2)
        gap_c = np.clip(pmax - np.maximum(p[r1, b1], p[r1, b2]), 0.0, CAP_DB)
        resc_cols.append(np.where(ok, np.maximum(0.0, gap_base - gap_c), 0.0))

    gap_k64 = np.clip(pmax - np.take_along_axis(p, order, 1).max(1), 0.0, CAP_DB).astype(np.float32)
    return slot_loss_db, np.column_stack(resc_cols).astype(np.float32), gap_k64


def _fit_one_hgb(xf, y_col, sw, seed_val):
    return HistGradientBoostingRegressor(
        max_iter=60, max_depth=4, min_samples_leaf=200,
        l2_regularization=1.0, random_state=seed_val,
    ).fit(xf, y_col, sample_weight=sw)


def fit_f14_models(xf, p, order, base, anchors, sw, seed):
    y_loss_db, y_resc_db, y_k64_db = f14_db_targets(p, order, base, anchors)
    hgb_loss = Parallel(n_jobs=4)(delayed(_fit_one_hgb)(xf, y_loss_db[:, j], sw, seed + j) for j in range(5))
    hgb_resc = Parallel(n_jobs=4)(delayed(_fit_one_hgb)(xf, y_resc_db[:, j], sw, seed + 10 + j) for j in range(y_resc_db.shape[1]))
    et_loss = ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=400, max_features=0.75, random_state=seed, n_jobs=4,
    ).fit(xf, y_loss_db, sample_weight=sw)
    et_resc = ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=400, max_features=0.75, random_state=seed + 100, n_jobs=4,
    ).fit(xf, y_resc_db, sample_weight=sw)
    et_k64_db = ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=300, max_features=0.75, random_state=seed + 200, n_jobs=4,
    ).fit(xf, y_k64_db, sample_weight=sw)
    return dict(hgb_loss=hgb_loss, hgb_resc=hgb_resc, et_loss=et_loss, et_resc=et_resc, et_k64_db=et_k64_db)


def predict_f14_components(mod, xv):
    return dict(
        hl_db=np.column_stack([m.predict(xv) for m in mod["hgb_loss"]]).astype(np.float32),
        hr_db=np.column_stack([m.predict(xv) for m in mod["hgb_resc"]]).astype(np.float32),
        el_db=mod["et_loss"].predict(xv).astype(np.float32),
        er_db=mod["et_resc"].predict(xv).astype(np.float32),
        k64_db=mod["et_k64_db"].predict(xv).astype(np.float32),
    )


def decode_f14(bin_comp, db_comp, cfg, order, base, anchors):
    _, w_db, lam, gate_kind, gate_thr, tau = cfg
    opts = f11_build_action_sets(order, base, anchors)

    bin_mat = score_action_matrix(bin_comp, "blend", order, base, anchors, lam=1.5)
    db_proxy = dict(hl=db_comp["hl_db"], hr=db_comp["hr_db"], el=db_comp["el_db"], er=db_comp["er_db"])
    db_mat = score_action_matrix(db_proxy, "blend", order, base, anchors, lam=lam) / CAP_DB

    joint = (1.0 - w_db) * bin_mat + w_db * db_mat
    cand = choose_from_scores(joint, opts, base, tau)
    if gate_kind == "excl":
        gate = bin_comp["ex"] > gate_thr
    else:
        gate = db_comp["k64_db"] > gate_thr
    return np.where(gate[:, None], cand, base).astype("uint8")


def inner_score_power(p_true, choices):
    row_ix = np.arange(len(p_true))[:, None]
    gap = p_true.max(1) - p_true[row_ix, choices].max(1)
    pct3 = 100.0 * float((gap <= 3.0).mean())
    loss = float(gap.mean(dtype="d"))
    return pct3, loss


def select_power_representative(inner_results_by_cfg):
    best_key = None
    best_cfg = None
    table = []
    for idx, (cname, vals) in enumerate(inner_results_by_cfg):
        pct3 = float(np.mean([v[0] for v in vals]))
        loss = float(np.mean([v[1] for v in vals]))
        utility = pct3 - 2.0 * loss
        table.append(dict(config=cname, inner_macro_pct=pct3, inner_loss_db=loss, inner_joint_utility=utility))
        key = (utility, -loss, -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_cfg = cname
    return best_cfg, table


def compute_power_comparison_table(val_bundle, f11_picks, f14_picks, f11_anchors_by_s):
    """Compute within-1 dB, within-3 dB, APL dB + bootstrap CIs vs GPS & F11, and hindsight APL ceiling."""
    gps_picks = {s: val_bundle[s]["gps_base"] for s in c.SCENARIOS}
    ref_picks = load_primary_ref_picks()["primary"]

    def _collect(seed_map, is_multiseed=True):
        s_maps = seed_map if is_multiseed else {218: seed_map}
        seed_stats = []
        boot_apl = []
        boot_3db = []
        boot_1db = []
        for sd, sm in s_maps.items():
            rng = np.random.default_rng(218)
            s_apl_draws, s_3db_draws, s_1db_draws = [], [], []
            scen_rows = []
            for s in c.SCENARIOS:
                vc = val_bundle[s]
                p, b = vc["p"], vc["blocks"]
                ids = sm[s]
                argmax = p.argmax(1)
                row_ix = np.arange(len(p))[:, None]
                gap = p.max(1) - p[row_ix, ids].max(1)
                hit1 = gap <= 1.0
                hit3 = gap <= 3.0
                sev = gap > 10.0
                top1 = ids[:, 0] == argmax
                top5 = np.any(ids == argmax[:, None], axis=1)
                scen_rows.append(dict(
                    s=s,
                    top1=100.0 * float(top1.mean()),
                    top5_exact=100.0 * float(top5.mean()),
                    hit_1db=100.0 * float(hit1.mean()),
                    hit_3db=100.0 * float(hit3.mean()),
                    apl_db=float(gap.mean(dtype="d")),
                    sev_10db=100.0 * float(sev.mean()),
                ))
                blocks, n_blk = np.unique(b, return_counts=True)
                draws = rng.integers(len(n_blk), size=(4000, len(n_blk)))
                sum_gap = np.array([float(gap[b == blk].sum(dtype="d")) for blk in blocks])
                cnt_3 = np.array([int(hit3[b == blk].sum()) for blk in blocks])
                cnt_1 = np.array([int(hit1[b == blk].sum()) for blk in blocks])
                denom = n_blk[draws].sum(1)
                s_apl_draws.append(sum_gap[draws].sum(1) / denom)
                s_3db_draws.append(100.0 * cnt_3[draws].sum(1) / denom)
                s_1db_draws.append(100.0 * cnt_1[draws].sum(1) / denom)
            df_s = pd.DataFrame(scen_rows).set_index("s")
            omit39_apl = float(df_s.loc[[36, 37, 38], "apl_db"].mean())
            omit39_3db = float(df_s.loc[[36, 37, 38], "hit_3db"].mean())
            m = df_s.mean().to_dict()
            m["omit39_apl"] = omit39_apl
            m["omit39_3db"] = omit39_3db
            seed_stats.append(m)
            boot_apl.append(np.mean(s_apl_draws, axis=0))
            boot_3db.append(np.mean(s_3db_draws, axis=0))
            boot_1db.append(np.mean(s_1db_draws, axis=0))
        agg = pd.DataFrame(seed_stats).mean().to_dict()
        return agg, np.mean(boot_apl, axis=0), np.mean(boot_3db, axis=0), np.mean(boot_1db, axis=0)

    g_agg, g_apl_b, g_3_b, g_1_b = _collect(gps_picks, is_multiseed=False)
    r_agg, r_apl_b, r_3_b, r_1_b = _collect(ref_picks, is_multiseed=False)
    f11_agg, f11_apl_b, f11_3_b, f11_1_b = _collect(f11_picks, is_multiseed=True)
    f14_agg, f14_apl_b, f14_3_b, f14_1_b = _collect(f14_picks, is_multiseed=True)

    # Diagnostic 173-action hindsight APL & 3dB ceiling
    ceil_rows = []
    for s in c.SCENARIOS:
        vc = val_bundle[s]
        ix = vc["ix"]
        p = vc["p"]
        pmax = p.max(1)
        gap_gps = pmax - p[np.arange(len(p))[:, None], vc["gps_base"]].max(1)
        opts = f11_build_action_sets(vc["order"][ix], vc["gps_base"][ix], f11_anchors_by_s[s])
        gap_opts = pmax[ix, None] - p[ix[:, None, None], opts.astype(np.int64)].max(2)
        best_gap_ix = np.minimum(gap_gps[ix], gap_opts.min(1))
        full_gap = gap_gps.copy()
        full_gap[ix] = best_gap_ix
        ceil_rows.append(dict(
            hit_1db=100.0 * float((full_gap <= 1.0).mean()),
            hit_3db=100.0 * float((full_gap <= 3.0).mean()),
            apl_db=float(full_gap.mean(dtype="d")),
            sev_10db=100.0 * float((full_gap > 10.0).mean()),
        ))
    ceil_agg = pd.DataFrame(ceil_rows).mean().to_dict()

    table_rows = []
    for name, agg, apl_b, d3_b, d1_b in [
        ("gps_shift9", g_agg, g_apl_b, g_3_b, g_1_b),
        ("beyond64_primary", r_agg, r_apl_b, r_3_b, r_1_b),
        ("f11_synthesis_hgb_panel_slot", f11_agg, f11_apl_b, f11_3_b, f11_1_b),
        ("f14_power_aware_f11", f14_agg, f14_apl_b, f14_3_b, f14_1_b),
    ]:
        ci_apl_gps = np.percentile(apl_b - g_apl_b, [2.5, 97.5])
        ci_apl_f11 = np.percentile(apl_b - f11_apl_b, [2.5, 97.5])
        ci_1db_f11 = np.percentile(d1_b - f11_1_b, [2.5, 97.5])
        table_rows.append(dict(
            method=name,
            top1=agg["top1"],
            top5_exact=agg["top5_exact"],
            hit_1db=agg["hit_1db"],
            hit_3db=agg["hit_3db"],
            apl_db=agg["apl_db"],
            sev_10db=agg["sev_10db"],
            omit39_apl_db=agg["omit39_apl"],
            omit39_3db=agg["omit39_3db"],
            delta_apl_vs_gps=agg["apl_db"] - g_agg["apl_db"],
            apl_gps_lo=float(ci_apl_gps[0]),
            apl_gps_hi=float(ci_apl_gps[1]),
            delta_apl_vs_f11=agg["apl_db"] - f11_agg["apl_db"],
            apl_f11_lo=float(ci_apl_f11[0]),
            apl_f11_hi=float(ci_apl_f11[1]),
            delta_1db_vs_f11=agg["hit_1db"] - f11_agg["hit_1db"],
            d1_f11_lo=float(ci_1db_f11[0]),
            d1_f11_hi=float(ci_1db_f11[1]),
        ))
    table_rows.append(dict(
        method="oracle_173action_ceiling_diag",
        top1=np.nan, top5_exact=np.nan,
        hit_1db=ceil_agg["hit_1db"], hit_3db=ceil_agg["hit_3db"],
        apl_db=ceil_agg["apl_db"], sev_10db=ceil_agg["sev_10db"],
    ))
    return pd.DataFrame(table_rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v3_f14_power")

    cache = build_crossfit_cache()
    val_bundle = load_val_bundle(verify_stage44=True)
    f11_comps = joblib.load(F11_OUT / "f11_cached_comps.joblib")
    src_hashes = {
        **study_sources(),
        "protocol_v3": c.digest(PROTOCOL_V3),
        "f11_freeze": c.digest(F11_OUT / "freeze.json"),
        "f14_script": c.digest(Path(__file__).resolve()),
    }

    inner_db_preds = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        mod = fit_f14_models(xf, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, seed=218)
        inner_db_preds[pair] = {}
        for held in c.SCENARIOS:
            if held in pair:
                continue
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            inner_db_preds[pair][held] = predict_f14_components(mod, xv)
        print(f"F14 inner pair {pair} fitted ({time.monotonic() - t0:.1f}s)", flush=True)

    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    f11_anchors_by_s = {}

    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        f11_meta = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
        f11_anchors_by_s[s] = f11_meta["anchors"]

        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            bin_pack = f11_comps["inner"][pair][held]
            db_comp = inner_db_preds[pair][held]
            for cfg in CONFIGS:
                pred_c = decode_f14(bin_pack["comp"], db_comp, cfg, ev["order"], ev["base"], bin_pack["anc"])
                cfg_scores[cfg[0]].append(inner_score_power(ev["p"], pred_c))

        rep_name, inner_tbl = select_power_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        rep_cfg = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)

        parts = [cache["outer"][tuple(k for k in ids if k != w)][w] for w in ids]
        outer_b = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        sw = scenario_weights(outer_b["scenarios"])
        anc = f11_meta["anchors"]

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])

        seed_models = {}
        for sd in SEEDS:
            mod = fit_f14_models(xf, outer_b["p"], outer_b["order"], outer_b["base"], anc, sw, seed=sd)
            seed_models[sd] = mod
            db_comp = predict_f14_components(mod, xv)
            bin_comp = f11_comps["val"][s][sd]
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_f14(bin_comp, db_comp, rep_cfg, vc["order"][ix], vc["gps_base"][ix], anc)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)

        jpath = OUT / f"fold{s}.joblib"
        atomic_joblib_dump(dict(anchors=anc, seed_models=seed_models), jpath)
        meta = dict(
            train=ids,
            representative=rep_name,
            config=dict(w_db=rep_cfg[1], lam=rep_cfg[2], gate_kind=rep_cfg[3], gate_thr=rep_cfg[4], tau=rep_cfg[5]),
            anchors=anc,
            inner_table=inner_tbl,
            f11_fold_sha256=c.digest(F11_OUT / f"fold{s}.json"),
            sha256=c.digest(jpath),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F14 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ref_picks = load_primary_ref_picks()["primary"]
    ev = evaluate_multiseed_picks(picks_by_seed, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label="f14_power_aware_f11")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    passed, reasons = passes_operational_rule(agg)
    agg["op_pass"] = bool(passed)
    agg["op_reasons"] = "; ".join(reasons) if reasons else "PASS"
    pd.DataFrame([agg]).to_csv(OUT / "summary.csv", index=False)
    ev["seed_df"].to_csv(OUT / "seeds.csv", index=False)
    ev["blocks"].to_csv(OUT / "blocks.csv", index=False)

    f11_picks = {sd: {s: np.load(F11_OUT / f"choices{s}_seed{sd}.npz")["primary"] for s in c.SCENARIOS} for sd in SEEDS}
    ptbl = compute_power_comparison_table(val_bundle, f11_picks, picks_by_seed, f11_anchors_by_s)
    ptbl.to_csv(OUT / "power_metrics.csv", index=False)

    print(
        f"\n[f14_power_aware_f11] macro={agg['macro']:.5f}% (std={agg['macro_std']:.4f}) | "
        f"vs GPS={agg['delta_gps_pp']:+.4f} pp | vs R0={agg['delta_ref_pp']:+.4f} pp | "
        f"LOSO_min={agg['loso_ref_min']:+.4f} pp | loss={agg['loss_db']:.4f} dB | "
        f"op={'PASS' if passed else 'MISS'} | {agg['elapsed_sec']}s",
        flush=True,
    )
    print(ptbl.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
