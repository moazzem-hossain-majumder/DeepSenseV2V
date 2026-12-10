"""Family 11 (Option A Synthesis): Documented 4x64 panel + scenario-balanced anchors + HGB/ET factorized slot-risk."""
import json
from itertools import combinations
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from src.beyond64 import c, REL, PAIRS, features as features_b64
from src.study_v2_common import (
    ROOT,
    SEEDS,
    INITIAL_REF,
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
from src.study_v2_families import (
    build_action_sets,
    choose_from_scores,
    mine_anchors,
    scenario_weights,
    score_inner_predictions,
    select_representative,
)

OUT = ROOT / "results/study_v3/f11_synthesis_hgb_panel_slot"
PROTOCOL_V3 = ROOT / "paper/STUDY_V3_GPU_SYNTHESIS.md"

CONFIGS = [
    ("hgb_panel_bal_lam15", "hgb", 1.5, 0.010, None),
    ("hgb_panel_bal_lam20", "hgb", 2.0, 0.015, None),
    ("et_panel_bal_lam15", "et", 1.5, 0.010, None),
    ("blend_hgb_et_lam15", "blend", 1.5, 0.010, None),
    ("blend_hgb_et_lam20", "blend", 2.0, 0.015, None),
    ("blend_gated_g15", "blend", 1.5, 0.005, 0.15),
]


def f11_candidates(order, anchors):
    """Build explicit per-row single (32 cols) and pair (13x2 cols) candidate indices."""
    n = len(order)
    center = order[:, :1].astype(int)[:, 0]
    p0 = center // 64
    pos = center % 64

    singles = []
    for r in REL:
        singles.append((center + int(r)) % 256)
    for bm in anchors:
        singles.append(np.full(n, int(bm), dtype=int))
    for dp in (1, 2, 3):
        pa = (p0 + dp) % 4
        singles.append(pa * 64 + pos)
        singles.append(pa * 64 + (63 - pos))
        singles.append(pa * 64 + 32)

    pairs = []
    for pr in PAIRS:
        pairs.append(((center + int(pr[0])) % 256, (center + int(pr[1])) % 256))
    p1, p2, p3 = (p0 + 1) % 4, (p0 + 2) % 4, (p0 + 3) % 4
    pairs.append((p1 * 64 + pos, p3 * 64 + pos))
    pairs.append((p1 * 64 + (63 - pos), p3 * 64 + (63 - pos)))
    pairs.append((p1 * 64 + 32, p3 * 64 + 32))
    pairs.append((p2 * 64 + pos, p2 * 64 + (63 - pos)))

    return singles, pairs


def f11_build_action_sets(order, base, anchors):
    singles, pairs = f11_candidates(order, anchors)
    return build_action_sets(
        order, base,
        single_rel=(), fixed=(), pair_rel=(),
        extra_single_beams=singles, extra_pair_beams=pairs,
    )


def f11_targets(p, order, base, anchors):
    n = len(p)
    row_ix = np.arange(n)[:, None]
    pmax = p.max(1)
    useful = (pmax[:, None] - p) <= 3.0
    base_hit = useful[row_ix, base].any(1)

    b_u = useful[row_ix, base]
    slot_loss = np.zeros((n, 5), dtype=np.float32)
    for k in range(5):
        other = np.delete(b_u, k, axis=1).any(1)
        slot_loss[:, k] = (base_hit & (~other)).astype(np.float32)

    allowed = np.ones((n, 256), dtype=bool)
    np.put_along_axis(allowed, order, False, axis=1)
    singles, pairs = f11_candidates(order, anchors)

    resc = []
    r1 = np.arange(n)
    for bm in singles:
        ok = allowed[r1, bm]
        resc.append((~base_hit) & ok & useful[r1, bm])
    for b1, b2 in pairs:
        ok = allowed[r1, b1] & allowed[r1, b2] & (b1 != b2)
        resc.append((~base_hit) & ok & (useful[r1, b1] | useful[r1, b2]))
    excl = (~np.take_along_axis(useful, order, 1).any(1)).astype(np.float32)
    return slot_loss, np.column_stack(resc).astype(np.float32), excl


def fit_f11_models(xf, p, order, base, anchors, sw, seed):
    y_loss, y_resc, y_excl = f11_targets(p, order, base, anchors)
    hgb_loss = [
        HistGradientBoostingRegressor(
            max_iter=60, max_depth=4, min_samples_leaf=200,
            l2_regularization=1.0, random_state=seed + j,
        ).fit(xf, y_loss[:, j], sample_weight=sw)
        for j in range(5)
    ]
    hgb_resc = [
        HistGradientBoostingRegressor(
            max_iter=60, max_depth=4, min_samples_leaf=200,
            l2_regularization=1.0, random_state=seed + 10 + j,
        ).fit(xf, y_resc[:, j], sample_weight=sw)
        for j in range(y_resc.shape[1])
    ]
    et_loss = ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=400, max_features=0.75, random_state=seed, n_jobs=4,
    ).fit(xf, y_loss, sample_weight=sw)
    et_resc = ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=400, max_features=0.75, random_state=seed + 100, n_jobs=4,
    ).fit(xf, y_resc, sample_weight=sw)
    et_excl = ExtraTreesRegressor(
        n_estimators=64, min_samples_leaf=300, max_features=0.75, random_state=seed + 200, n_jobs=4,
    ).fit(xf, y_excl, sample_weight=sw)
    return dict(hgb_loss=hgb_loss, hgb_resc=hgb_resc, et_loss=et_loss, et_resc=et_resc, et_excl=et_excl)


def predict_f11_components(mod, xv):
    return dict(
        hl=np.column_stack([m.predict(xv) for m in mod["hgb_loss"]]).astype(np.float32),
        hr=np.column_stack([m.predict(xv) for m in mod["hgb_resc"]]).astype(np.float32),
        el=mod["et_loss"].predict(xv).astype(np.float32),
        er=mod["et_resc"].predict(xv).astype(np.float32),
        ex=mod["et_excl"].predict(xv).astype(np.float32),
    )


def score_action_matrix(comp, kind, order, base, anchors, lam):
    if kind == "hgb":
        pl, pr = comp["hl"], comp["hr"]
    elif kind == "et":
        pl, pr = comp["el"], comp["er"]
    elif kind == "blend":
        pl = 0.5 * comp["hl"] + 0.5 * comp["el"]
        pr = 0.5 * comp["hr"] + 0.5 * comp["er"]
    else:
        raise ValueError(kind)

    n = len(base)
    m_single = 32
    m_pair = 13
    scores = np.empty((n, 5 * m_single + m_pair), dtype=np.float64)
    for b_idx in range(m_single):
        for slot in range(5):
            scores[:, 5 * b_idx + slot] = pr[:, b_idx] - lam * pl[:, slot]

    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]
    row_ix = np.arange(n)
    far_loss = pl[row_ix, far[:, 0]] + pl[row_ix, far[:, 1]]
    for p_idx in range(m_pair):
        scores[:, 5 * m_single + p_idx] = pr[:, m_single + p_idx] - lam * far_loss
    return scores


def decode_f11(comp, cfg, order, base, anchors):
    _, kind, lam, tau, gamma = cfg
    opts = f11_build_action_sets(order, base, anchors)
    scores = score_action_matrix(comp, kind, order, base, anchors, lam)
    cand = choose_from_scores(scores, opts, base, tau)
    if gamma is not None:
        cand = np.where((comp["ex"] > gamma)[:, None], cand, base).astype("uint8")
    return cand


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v3_f11")
    cache = build_crossfit_cache()
    val_bundle = load_val_bundle(verify_stage44=True)
    src_hashes = {**study_sources(), "protocol_v3": c.digest(PROTOCOL_V3), "f11_script": c.digest(Path(__file__).resolve())}

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        mod = fit_f11_models(xf, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, seed=218)
        inner_cache[pair] = (anc, mod)
        print(f"F11 inner pair {pair} fitted ({time.monotonic() - t0:.1f}s)", flush=True)

    # Also cache inner held predictions for f13 reuse
    inner_oof_preds = {}
    for pair in combinations(c.SCENARIOS, 2):
        anc, mod = inner_cache[pair]
        inner_oof_preds[pair] = {}
        for held in c.SCENARIOS:
            if held in pair:
                continue
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            inner_oof_preds[pair][held] = dict(anc=anc, comp=predict_f11_components(mod, xv))

    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    val_comps_by_s_seed = {s: {} for s in c.SCENARIOS}

    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            pack = inner_oof_preds[pair][held]
            for cfg in CONFIGS:
                pred_c = decode_f11(pack["comp"], cfg, ev["order"], ev["base"], pack["anc"])
                cfg_scores[cfg[0]].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        rep_cfg = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)

        parts = [cache["outer"][tuple(k for k in ids if k != w)][w] for w in ids]
        outer_b = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode="scenario_balanced")

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])

        seed_models = {}
        for sd in SEEDS:
            mod = fit_f11_models(xf, outer_b["p"], outer_b["order"], outer_b["base"], anc, sw, seed=sd)
            seed_models[sd] = mod
            comp = predict_f11_components(mod, xv)
            val_comps_by_s_seed[s][sd] = comp
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_f11(comp, rep_cfg, vc["order"][ix], vc["gps_base"][ix], anc)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)

        jpath = OUT / f"fold{s}.joblib"
        atomic_joblib_dump(dict(anchors=anc, seed_models=seed_models), jpath)
        meta = dict(
            train=ids,
            representative=rep_name,
            config=dict(kind=rep_cfg[1], lam=rep_cfg[2], tau=rep_cfg[3], gamma=rep_cfg[4]),
            anchors=anc,
            inner_table=inner_tbl,
            sha256=c.digest(jpath),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F11 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_joblib_dump(dict(inner=inner_oof_preds, val=val_comps_by_s_seed), OUT / "f11_cached_comps.joblib")
    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ref_picks = load_primary_ref_picks()["primary"]
    ev = evaluate_multiseed_picks(picks_by_seed, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label="f11_synthesis_hgb_panel_slot")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    passed, reasons = passes_operational_rule(agg)
    agg["op_pass"] = bool(passed)
    agg["op_reasons"] = "; ".join(reasons) if reasons else "PASS"
    pd.DataFrame([agg]).to_csv(OUT / "summary.csv", index=False)
    ev["seed_df"].to_csv(OUT / "seeds.csv", index=False)
    ev["blocks"].to_csv(OUT / "blocks.csv", index=False)

    print(
        f"\n[f11_synthesis_hgb_panel_slot] macro={agg['macro']:.5f}% (std={agg['macro_std']:.4f}) | "
        f"vs GPS={agg['delta_gps_pp']:+.4f} pp | vs Ref={agg['delta_ref_pp']:+.4f} pp | "
        f"LOSO_min={agg['loso_ref_min']:+.4f} pp | loss={agg['loss_db']:.4f} dB | "
        f"op={'PASS' if passed else 'MISS'} ({agg['op_reasons']}) | {agg['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
