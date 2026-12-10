"""Run 10 prespecified Study V2 experiment families with leak-free inner-fold selection and 3-seed validation."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from src import beyond64 as b64
from src import temporal_rgb as trgb
from src.beyond64 import c, tr, REL, PAIRS, features as features_b64
from src.study_v2_common import (
    ROOT,
    CACHE_DIR,
    SEEDS,
    INITIAL_REF,
    GPS_REF_MACRO,
    EXPLORATORY_HIGH_MACRO,
    TRACKER_PATH,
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

OUT_ROOT = ROOT / "results/study_v2"

FAMILY_ORDER = [
    "f01_context_switch",
    "f02_balanced_anchors",
    "f03_slot_risk",
    "f04_panel_candidates",
    "f05_rgb_beyond64",
    "f06_weighted_asymmetric",
    "f07_power_deficit",
    "f08_model_classes",
    "f09_exclusion_gated",
    "f10_causal_multihorizon_ema",
]


# ---------------------------------------------------------------------------
# Generic action-space & helper utilities
# ---------------------------------------------------------------------------

def build_action_sets(order, base, single_rel=(), fixed=(), pair_rel=(),
                      extra_single_beams=None, extra_pair_beams=None):
    """Build 5-beam substitution action menu (N, M, 5) preserving 5 distinct beams outside K64."""
    n = len(base)
    center = order[:, :1].astype(int)
    allowed = np.ones((n, 256), dtype=bool)
    np.put_along_axis(allowed, order, False, axis=1)
    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]

    singles_cols = []
    for r in single_rel:
        singles_cols.append(((center[:, 0] + int(r)) % 256).astype(int))
    for bm in fixed:
        singles_cols.append(np.full(n, int(bm), dtype=int))
    if extra_single_beams is not None:
        for col in extra_single_beams:
            singles_cols.append(np.asarray(col, dtype=int))

    pair_list = []
    for pr in pair_rel:
        pair_list.append((((center[:, 0] + int(pr[0])) % 256).astype(int),
                          ((center[:, 0] + int(pr[1])) % 256).astype(int)))
    if extra_pair_beams is not None:
        for b1, b2 in extra_pair_beams:
            pair_list.append((np.asarray(b1, dtype=int), np.asarray(b2, dtype=int)))

    m_tot = 5 * len(singles_cols) + len(pair_list)
    sets = np.empty((n, m_tot, 5), dtype="uint8")
    row_ix = np.arange(n)
    col_ptr = 0
    for beam in singles_cols:
        ok = allowed[row_ix, beam]
        for slot in range(5):
            a = sets[:, col_ptr]
            a[:] = base
            a[ok, slot] = beam[ok]
            col_ptr += 1

    for b1, b2 in pair_list:
        ok = allowed[row_ix, b1] & allowed[row_ix, b2] & (b1 != b2)
        a = sets[:, col_ptr]
        a[:] = base
        rows_ok = np.flatnonzero(ok)
        a[rows_ok[:, None], far[rows_ok]] = np.column_stack((b1[rows_ok], b2[rows_ok]))
        col_ptr += 1

    return sets


def choose_from_scores(pred, sets, base, margin):
    valid = (sets != base[:, None, :]).any(2)
    scores = np.where(valid, pred, -np.inf)
    j = scores.argmax(1)
    rows = np.arange(len(base))
    best_s = scores[rows, j]
    return np.where((best_s > margin)[:, None], sets[rows, j], base).astype("uint8")


def scenario_weights(scenarios: np.ndarray) -> np.ndarray:
    u, counts = np.unique(scenarios, return_counts=True)
    w_map = {int(k): 1.0 / (len(u) * float(cnt)) for k, cnt in zip(u, counts)}
    w = np.array([w_map[int(s)] for s in scenarios], dtype=np.float64)
    return w * (len(scenarios) / w.sum())


def block_weights(scenarios: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    keys = [f"{int(s)}:{int(b)}" for s, b in zip(scenarios, blocks)]
    uniq, counts = np.unique(keys, return_counts=True)
    w_map = {k: 1.0 / (len(uniq) * float(cnt)) for k, cnt in zip(uniq, counts)}
    w = np.array([w_map[k] for k in keys], dtype=np.float64)
    return w * (len(keys) / w.sum())


def mine_anchors(p: np.ndarray, order: np.ndarray, scenarios: np.ndarray = None,
                 blocks: np.ndarray = None, mode: str = "original", k_picks: int = 8) -> list[int]:
    useful = (p.max(1, keepdims=True) - p) <= 3.0
    excl_mask = ~np.take_along_axis(useful, order, 1).any(1)
    u_excl = useful[excl_mask]
    if len(u_excl) == 0:
        return list(range(k_picks))

    if mode == "original":
        w = np.ones(len(u_excl), dtype=np.float64)
    elif mode == "scenario_balanced":
        w = scenario_weights(scenarios[excl_mask])
    elif mode == "block_balanced":
        w = block_weights(scenarios[excl_mask], blocks[excl_mask])
    elif mode == "block_capped":
        keys = np.array([f"{int(s)}:{int(b)}" for s, b in zip(scenarios[excl_mask], blocks[excl_mask])])
        w = np.ones(len(u_excl), dtype=np.float64)
        tot = float(w.sum())
        for k in np.unique(keys):
            m = keys == k
            blk_sum = float(w[m].sum())
            if blk_sum > 0.15 * tot:
                w[m] *= (0.15 * tot) / blk_sum
    elif mode == "scenario_roundrobin":
        sc_excl = scenarios[excl_mask]
        uniq_sc = sorted(np.unique(sc_excl).tolist())
        covered = np.zeros(len(u_excl), dtype=bool)
        picks = []
        for step in range(k_picks):
            sc = uniq_sc[step % len(uniq_sc)]
            m = (~covered) & (sc_excl == sc)
            if not m.any():
                m = ~covered
            scores = u_excl[m].sum(0).astype(np.float64)
            for p_idx in picks:
                scores[p_idx] = -1.0
            j = int(scores.argmax())
            picks.append(j)
            covered |= u_excl[:, j]
        return picks
    else:
        raise ValueError(mode)

    covered = np.zeros(len(u_excl), dtype=bool)
    picks = []
    for _ in range(k_picks):
        rem_w = np.where(~covered, w, 0.0)
        scores = rem_w @ u_excl.astype(np.float64)
        for p_idx in picks:
            scores[p_idx] = -1.0
        j = int(scores.argmax())
        picks.append(j)
        covered |= u_excl[:, j]
    return picks


def et_fit(X, Y, seed=218, leaf=500, n_est=64, max_depth=None, sample_weight=None):
    return ExtraTreesRegressor(
        n_estimators=n_est,
        min_samples_leaf=leaf,
        max_depth=max_depth,
        max_features=0.75,
        random_state=seed,
        n_jobs=4,
    ).fit(X, Y, sample_weight=sample_weight)


def assemble_outer_parts(cache_outer, ids):
    parts = [cache_outer[tuple(k for k in ids if k != w)][w] for w in ids]
    return {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}


def score_inner_predictions(p_true, choices, base_choices):
    row_ix = np.arange(len(p_true))[:, None]
    pmax = p_true.max(1)
    gap = pmax - p_true[row_ix, choices].max(1)
    hits = 100.0 * float((gap <= 3.0).mean())
    loss = float(gap.mean(dtype="d"))
    return hits, loss


def select_representative(inner_results_by_cfg):
    """inner_results_by_cfg: list of (cfg_name, list_of_(pct, loss))."""
    best_key = None
    best_cfg = None
    table = []
    for idx, (cfg_name, vals) in enumerate(inner_results_by_cfg):
        mean_pct = float(np.mean([v[0] for v in vals]))
        mean_loss = float(np.mean([v[1] for v in vals]))
        table.append(dict(config=cfg_name, inner_macro_pct=mean_pct, inner_loss_db=mean_loss))
        key = (mean_pct, -mean_loss, -idx)
        if best_key is None or key > best_key:
            best_key = key
            best_cfg = cfg_name
    return best_cfg, table


def build_rgb_cache() -> dict:
    """Build or verify cached 9-frame temporal & static RGB descriptors for train and val."""
    path = CACHE_DIR / "rgb_cache.joblib"
    meta_path = CACHE_DIR / "rgb_cache.json"
    hashes = {f"s{s}": trgb.verify(s) for s in c.SCENARIOS}
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("hashes") == hashes and c.digest(path) == meta.get("sha256"):
            return joblib.load(path)
    out = {"train": {}, "val": {}}
    for s in c.SCENARIOS:
        for split in ("train", "val"):
            ix, temp, still = trgb.visual(s, split)
            out[split][s] = (ix.astype(np.int32), temp.astype(np.float32), still.astype(np.float32))
    atomic_joblib_dump(out, path)
    atomic_write_text(meta_path, json.dumps({"hashes": hashes, "sha256": c.digest(path)}, indent=2) + "\n")
    return out


# ---------------------------------------------------------------------------
# Family 1: Context switch among {GPS, relative, fixed}
# ---------------------------------------------------------------------------

def _f01_build_meta(bundle, is_outer_parts=False, outer_cache=None, ids=None):
    """Build leak-free out-of-sample relative and fixed predictions on a training bundle."""
    n = len(bundle["x"])
    rel_pred_best = np.zeros(n, dtype=np.float32)
    fix_pred_best = np.zeros(n, dtype=np.float32)
    rel_hits = np.zeros(n, dtype=np.float32)
    fix_hits = np.zeros(n, dtype=np.float32)
    rel_chg = np.zeros(n, dtype=np.float32)
    fix_chg = np.zeros(n, dtype=np.float32)
    agree = np.zeros(n, dtype=np.float32)

    if is_outer_parts:
        # 3-fold by scenario inside ids
        groups = [bundle["scenarios"] == w for w in ids]
    else:
        # 3-fold by intact recording blocks inside pair
        keys = np.array([f"{int(s)}:{int(b)}" for s, b in zip(bundle["scenarios"], bundle["blocks"])])
        uniq = np.sort(np.unique(keys))
        grp_map = {k: i % 3 for i, k in enumerate(uniq)}
        g_arr = np.array([grp_map[k] for k in keys])
        groups = [g_arr == g for g in range(3)]

    row_ix = np.arange(n)[:, None]
    base_hit = (bundle["p"].max(1) - bundle["p"][row_ix, bundle["base"]].max(1)) <= 3.0

    for m_val in groups:
        m_fit = ~m_val
        anchors = mine_anchors(bundle["p"][m_fit], bundle["order"][m_fit], mode="original")
        xf = features_b64(bundle["x"][m_fit], bundle["order"][m_fit], bundle["base"][m_fit])
        xv = features_b64(bundle["x"][m_val], bundle["order"][m_val], bundle["base"][m_val])

        opts_rel_fit = build_action_sets(bundle["order"][m_fit], bundle["base"][m_fit], single_rel=REL, pair_rel=PAIRS)
        opts_fix_fit = build_action_sets(bundle["order"][m_fit], bundle["base"][m_fit], fixed=anchors)
        y_rel_fit = c.outcomes(bundle["p"][m_fit], opts_rel_fit)
        y_fix_fit = c.outcomes(bundle["p"][m_fit], opts_fix_fit)
        b_hit_fit = (bundle["p"][m_fit].max(1) - bundle["p"][m_fit][np.arange(m_fit.sum())[:, None], bundle["base"][m_fit]].max(1)) <= 3.0

        m_rel = et_fit(xf, y_rel_fit - b_hit_fit[:, None], seed=218, leaf=500)
        m_fix = et_fit(xf, y_fix_fit - b_hit_fit[:, None], seed=218, leaf=500)

        opts_rel_val = build_action_sets(bundle["order"][m_val], bundle["base"][m_val], single_rel=REL, pair_rel=PAIRS)
        opts_fix_val = build_action_sets(bundle["order"][m_val], bundle["base"][m_val], fixed=anchors)
        pr = m_rel.predict(xv)
        pf = m_fix.predict(xv)

        c_rel = choose_from_scores(pr, opts_rel_val, bundle["base"][m_val], 0.005)
        c_fix = choose_from_scores(pf, opts_fix_val, bundle["base"][m_val], 0.005)

        rel_pred_best[m_val] = np.where((opts_rel_val != bundle["base"][m_val][:, None, :]).any(2), pr, -np.inf).max(1)
        fix_pred_best[m_val] = np.where((opts_fix_val != bundle["base"][m_val][:, None, :]).any(2), pf, -np.inf).max(1)
        rel_chg[m_val] = (c_rel != bundle["base"][m_val]).sum(1)
        fix_chg[m_val] = (c_fix != bundle["base"][m_val]).sum(1)
        agree[m_val] = np.all(np.sort(c_rel, axis=1) == np.sort(c_fix, axis=1), axis=1).astype(np.float32)

        r_val = np.arange(m_val.sum())[:, None]
        pmax_v = bundle["p"][m_val].max(1)
        rel_hits[m_val] = ((pmax_v - bundle["p"][m_val][r_val, c_rel].max(1)) <= 3.0).astype(np.float32)
        fix_hits[m_val] = ((pmax_v - bundle["p"][m_val][r_val, c_fix].max(1)) <= 3.0).astype(np.float32)

    # Also fit full models on whole bundle for predicting downstream val
    anchors_full = mine_anchors(bundle["p"], bundle["order"], mode="original")
    x_full = features_b64(bundle["x"], bundle["order"], bundle["base"])
    opts_rel_full = build_action_sets(bundle["order"], bundle["base"], single_rel=REL, pair_rel=PAIRS)
    opts_fix_full = build_action_sets(bundle["order"], bundle["base"], fixed=anchors_full)
    m_rel_full = et_fit(x_full, c.outcomes(bundle["p"], opts_rel_full) - base_hit[:, None], seed=218, leaf=500)
    m_fix_full = et_fit(x_full, c.outcomes(bundle["p"], opts_fix_full) - base_hit[:, None], seed=218, leaf=500)

    meta_x = np.column_stack((x_full, rel_pred_best, fix_pred_best, agree, rel_chg, fix_chg)).astype(np.float32)
    targets = np.column_stack((rel_hits - base_hit, fix_hits - base_hit)).astype(np.float32)
    return dict(meta_x=meta_x, targets=targets, anchors=anchors_full, m_rel=m_rel_full, m_fix=m_fix_full)


def _f01_predict(meta_model, bundle_fit_artifacts, x_eval, order_eval, base_eval, margin):
    xf = features_b64(x_eval, order_eval, base_eval)
    opts_rel = build_action_sets(order_eval, base_eval, single_rel=REL, pair_rel=PAIRS)
    opts_fix = build_action_sets(order_eval, base_eval, fixed=bundle_fit_artifacts["anchors"])
    pr = bundle_fit_artifacts["m_rel"].predict(xf)
    pf = bundle_fit_artifacts["m_fix"].predict(xf)
    c_rel = choose_from_scores(pr, opts_rel, base_eval, 0.005)
    c_fix = choose_from_scores(pf, opts_fix, base_eval, 0.005)

    rel_best = np.where((opts_rel != base_eval[:, None, :]).any(2), pr, -np.inf).max(1)
    fix_best = np.where((opts_fix != base_eval[:, None, :]).any(2), pf, -np.inf).max(1)
    agree = np.all(np.sort(c_rel, axis=1) == np.sort(c_fix, axis=1), axis=1).astype(np.float32)
    mx = np.column_stack((xf, rel_best, fix_best, agree, (c_rel != base_eval).sum(1), (c_fix != base_eval).sum(1))).astype(np.float32)

    gate_pred = meta_model.predict(mx)
    best_arm = gate_pred.argmax(1)
    best_gain = gate_pred[np.arange(len(mx)), best_arm]
    out = base_eval.copy()
    use_rel = (best_gain > margin) & (best_arm == 0)
    use_fix = (best_gain > margin) & (best_arm == 1)
    out[use_rel] = c_rel[use_rel]
    out[use_fix] = c_fix[use_fix]
    return out


def run_f01(cache, val_bundle):
    configs = [(f"leaf{leaf}_m{str(m).replace('.', '')}", leaf, m)
               for leaf in (300, 700) for m in (0.005, 0.015, 0.030)]
    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        art = _f01_build_meta(b_tr, is_outer_parts=False)
        sw = scenario_weights(b_tr["scenarios"])
        models_leaf = {leaf: et_fit(art["meta_x"], art["targets"], seed=218, leaf=leaf, sample_weight=sw)
                       for leaf in (300, 700)}
        inner_cache[pair] = (art, models_leaf)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            art, models_leaf = inner_cache[pair]
            ev = cache["outer"][pair][held]
            for cname, leaf, margin in configs:
                pred_c = _f01_predict(models_leaf[leaf], art, ev["x"], ev["order"], ev["base"], margin)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        rep_leaf, rep_margin = next((leaf, m) for n, leaf, m in configs if n == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        outer_art = _f01_build_meta(outer_b, is_outer_parts=True, ids=ids)
        sw = scenario_weights(outer_b["scenarios"])
        vc = val_bundle[s]
        ix = vc["ix"]
        seed_models = {}
        for sd in SEEDS:
            gm = et_fit(outer_art["meta_x"], outer_art["targets"], seed=sd, leaf=rep_leaf, sample_weight=sw)
            seed_models[sd] = gm
            pred_ix = _f01_predict(gm, outer_art, vc["x_long"], vc["order"][ix], vc["gps_base"][ix], rep_margin)
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = pred_ix
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, leaf=rep_leaf, margin=rep_margin,
                      anchors=outer_art["anchors"], inner_table=inner_tbl),
            model_obj=dict(outer_art=outer_art, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 2: Balanced anchors + drop-dominant-block check
# ---------------------------------------------------------------------------

def run_f02(cache, val_bundle):
    configs = [
        ("scen_bal_m005", "scenario_balanced", 0.005),
        ("blk_bal_m005", "block_balanced", 0.005),
        ("blk_cap_m005", "block_capped", 0.005),
        ("scen_rr_m005", "scenario_roundrobin", 0.005),
        ("scen_bal_m015", "scenario_balanced", 0.015),
        ("blk_bal_m015", "block_balanced", 0.015),
    ]
    modes = sorted(set(x[1] for x in configs))

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf))[:, None], b_tr["base"]].max(1)) <= 3.0
        inner_cache[pair] = {}
        for md in modes:
            anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode=md)
            opts = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
            y = c.outcomes(b_tr["p"], opts) - bhit[:, None]
            inner_cache[pair][md] = (anc, et_fit(xf, y, seed=218, leaf=500))

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    drop_rows = []
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            for cname, md, margin in configs:
                anc, mod = inner_cache[pair][md]
                opts_v = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
                pred_c = choose_from_scores(mod.predict(xv), opts_v, ev["base"], margin)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        rep_mode, rep_margin = next((md, m) for n, md, m in configs if n == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf))[:, None], outer_b["base"]].max(1)) <= 3.0
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode=rep_mode)
        opts = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y = c.outcomes(outer_b["p"], opts) - bhit[:, None]

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        opts_v = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        seed_models = {}
        for sd in SEEDS:
            mod = et_fit(xf, y, seed=sd, leaf=500)
            seed_models[sd] = mod
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = choose_from_scores(mod.predict(xv), opts_v, vc["gps_base"][ix], rep_margin)
            picks_by_seed[sd][s] = full_ids

        # Mandatory diagnostic: drop dominant exclusion block in training for seed 218
        excl = ~np.take_along_axis((outer_b["p"].max(1, keepdims=True) - outer_b["p"]) <= 3.0, outer_b["order"], 1).any(1)
        blk_keys = np.array([f"{int(sc)}:{int(bl)}" for sc, bl in zip(outer_b["scenarios"], outer_b["blocks"])])
        uniq_b = np.unique(blk_keys)
        dom_blk = max(uniq_b, key=lambda bk: int((excl & (blk_keys == bk)).sum()))
        keep_m = blk_keys != dom_blk
        anc_drop = mine_anchors(outer_b["p"][keep_m], outer_b["order"][keep_m], outer_b["scenarios"][keep_m], outer_b["blocks"][keep_m], mode=rep_mode)
        opts_drop = build_action_sets(outer_b["order"][keep_m], outer_b["base"][keep_m], single_rel=REL, fixed=anc_drop, pair_rel=PAIRS)
        y_drop = c.outcomes(outer_b["p"][keep_m], opts_drop) - bhit[keep_m, None]
        m_drop = et_fit(xf[keep_m], y_drop, seed=218, leaf=500)
        opts_v_drop = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc_drop, pair_rel=PAIRS)
        pred_drop = choose_from_scores(m_drop.predict(xv), opts_v_drop, vc["gps_base"][ix], rep_margin)
        full_drop = vc["gps_base"].copy()
        full_drop[ix] = pred_drop
        pct_full, loss_full = score_inner_predictions(vc["p"], picks_by_seed[218][s], vc["gps_base"])
        pct_drop, loss_drop = score_inner_predictions(vc["p"], full_drop, vc["gps_base"])
        drop_rows.append(dict(scenario=s, dropped_block=dom_blk, rep_mode=rep_mode,
                              anchors_full=anc, anchors_drop=anc_drop,
                              seed218_full_pct=pct_full, seed218_drop_pct=pct_drop,
                              delta_drop_pp=pct_drop - pct_full))

        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, mode=rep_mode, margin=rep_margin,
                      anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )

    drop_df = pd.DataFrame(drop_rows)
    out_dir = OUT_ROOT / "f02_balanced_anchors"
    out_dir.mkdir(parents=True, exist_ok=True)
    drop_df.to_csv(out_dir / "drop_dominant_block.csv", index=False)
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 3: Coverage-loss-aware slot replacement
# ---------------------------------------------------------------------------

def _f03_targets(p, order, base, anchors):
    """Return 5 slot-loss targets and 32 rescue targets (15 REL + 8 fixed + 9 PAIRS)."""
    row_ix = np.arange(len(p))[:, None]
    pmax = p.max(1)
    useful = (pmax[:, None] - p) <= 3.0
    base_hit = useful[row_ix, base].any(1)

    # Slot k loss: base hits ONLY because of slot k
    slot_loss = np.zeros((len(p), 5), dtype=np.float32)
    b_u = useful[row_ix, base]
    for k in range(5):
        other = np.delete(b_u, k, axis=1).any(1)
        slot_loss[:, k] = (base_hit & (~other)).astype(np.float32)

    center = order[:, :1].astype(int)
    allowed = np.ones((len(p), 256), dtype=bool)
    np.put_along_axis(allowed, order, False, axis=1)

    cands = []
    for r in REL:
        bm = (center[:, 0] + int(r)) % 256
        ok = allowed[np.arange(len(p)), bm]
        cands.append((~base_hit) & ok & useful[np.arange(len(p)), bm])
    for bm in anchors:
        ok = allowed[:, int(bm)]
        cands.append((~base_hit) & ok & useful[:, int(bm)])
    for pr in PAIRS:
        b1 = (center[:, 0] + int(pr[0])) % 256
        b2 = (center[:, 0] + int(pr[1])) % 256
        ok = allowed[np.arange(len(p)), b1] & allowed[np.arange(len(p)), b2]
        cands.append((~base_hit) & ok & (useful[np.arange(len(p)), b1] | useful[np.arange(len(p)), b2]))
    rescue = np.column_stack(cands).astype(np.float32)
    return slot_loss, rescue


def _f03_decode(p_loss, p_rescue, order, base, anchors, lam, tau):
    n = len(base)
    opts = build_action_sets(order, base, single_rel=REL, fixed=anchors, pair_rel=PAIRS)
    m_single = len(REL) + len(anchors)
    scores = np.empty((n, 5 * m_single + len(PAIRS)), dtype=np.float64)

    for b_idx in range(m_single):
        for slot in range(5):
            scores[:, 5 * b_idx + slot] = p_rescue[:, b_idx] - lam * p_loss[:, slot]

    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]
    row_ix = np.arange(n)
    far_loss = p_loss[row_ix, far[:, 0]] + p_loss[row_ix, far[:, 1]]
    for p_idx in range(len(PAIRS)):
        scores[:, 5 * m_single + p_idx] = p_rescue[:, m_single + p_idx] - lam * far_loss

    return choose_from_scores(scores, opts, base, tau)


def run_f03(cache, val_bundle):
    configs = [(f"lam{str(lam).replace('.', '')}_t{str(tau).replace('.', '')}", lam, tau)
               for lam in (1.0, 1.5, 2.5) for tau in (0.005, 0.020)]

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        y_loss, y_resc = _f03_targets(b_tr["p"], b_tr["order"], b_tr["base"], anc)
        sw = scenario_weights(b_tr["scenarios"])
        m_loss = et_fit(xf, y_loss, seed=218, leaf=400, sample_weight=sw)
        m_resc = et_fit(xf, y_resc, seed=218, leaf=400, sample_weight=sw)
        inner_cache[pair] = (anc, m_loss, m_resc)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            anc, m_loss, m_resc = inner_cache[pair]
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            pl, pr = m_loss.predict(xv), m_resc.predict(xv)
            for cname, lam, tau in configs:
                pred_c = _f03_decode(pl, pr, ev["order"], ev["base"], anc, lam, tau)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        rep_lam, rep_tau = next((lam, tau) for n, lam, tau in configs if n == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode="scenario_balanced")
        y_loss, y_resc = _f03_targets(outer_b["p"], outer_b["order"], outer_b["base"], anc)
        sw = scenario_weights(outer_b["scenarios"])

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        seed_models = {}
        for sd in SEEDS:
            ml = et_fit(xf, y_loss, seed=sd, leaf=400, sample_weight=sw)
            mr = et_fit(xf, y_resc, seed=sd, leaf=400, sample_weight=sw)
            seed_models[sd] = (ml, mr)
            pred_ix = _f03_decode(ml.predict(xv), mr.predict(xv), vc["order"][ix], vc["gps_base"][ix], anc, rep_lam, rep_tau)
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = pred_ix
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, lam=rep_lam, tau=rep_tau, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 4: Panel-aware & geometry-relative candidates
# ---------------------------------------------------------------------------

def _f04_panel_opts(order, base, mode, anchors=()):
    center = order[:, :1].astype(int)[:, 0]
    p0 = center // 64
    pos = center % 64
    extra_s = []
    extra_p = []
    if mode in ("panel_sm", "panel_sm_pairs", "panel_circ", "panel_bal"):
        for dp in (1, 2, 3):
            pa = (p0 + dp) % 4
            extra_s.append(pa * 64 + pos)
            extra_s.append(pa * 64 + (63 - pos))
            extra_s.append(pa * 64 + 32)
    if mode == "panel_grid":
        for dp in (1, 2, 3):
            pa = (p0 + dp) % 4
            for g in (8, 20, 32, 44, 56):
                extra_s.append(pa * 64 + g)
    if mode == "panel_sm_pairs":
        p1, p2, p3 = (p0 + 1) % 4, (p0 + 2) % 4, (p0 + 3) % 4
        extra_p.append((p1 * 64 + pos, p3 * 64 + pos))
        extra_p.append((p1 * 64 + (63 - pos), p3 * 64 + (63 - pos)))
        extra_p.append((p1 * 64 + 32, p3 * 64 + 32))
        extra_p.append((p2 * 64 + pos, p2 * 64 + (63 - pos)))

    s_rel = REL if mode in ("panel_circ", "panel_bal") else ()
    p_rel = PAIRS if mode in ("panel_circ", "panel_bal") else ()
    fix = anchors if mode == "panel_bal" else ()
    return build_action_sets(
        order, base, single_rel=s_rel, fixed=fix, pair_rel=p_rel,
        extra_single_beams=extra_s, extra_pair_beams=extra_p,
    )


def run_f04(cache, val_bundle):
    configs = [
        ("panel_sm_m005", "panel_sm", 0.005),
        ("panel_sm_pairs_m005", "panel_sm_pairs", 0.005),
        ("panel_grid_m005", "panel_grid", 0.005),
        ("panel_circ_m005", "panel_circ", 0.005),
        ("panel_circ_m015", "panel_circ", 0.015),
        ("panel_bal_m010", "panel_bal", 0.010),
    ]
    modes = sorted(set(x[1] for x in configs))

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf))[:, None], b_tr["base"]].max(1)) <= 3.0
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        inner_cache[pair] = {"anchors": anc}
        for md in modes:
            opts = _f04_panel_opts(b_tr["order"], b_tr["base"], md, anchors=anc)
            y = c.outcomes(b_tr["p"], opts) - bhit[:, None]
            inner_cache[pair][md] = et_fit(xf, y, seed=218, leaf=500, sample_weight=sw)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            anc = inner_cache[pair]["anchors"]
            for cname, md, margin in configs:
                opts_v = _f04_panel_opts(ev["order"], ev["base"], md, anchors=anc)
                pred_c = choose_from_scores(inner_cache[pair][md].predict(xv), opts_v, ev["base"], margin)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        rep_mode, rep_margin = next((md, m) for n, md, m in configs if n == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf))[:, None], outer_b["base"]].max(1)) <= 3.0
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode="scenario_balanced")
        opts = _f04_panel_opts(outer_b["order"], outer_b["base"], rep_mode, anchors=anc)
        y = c.outcomes(outer_b["p"], opts) - bhit[:, None]

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        opts_v = _f04_panel_opts(vc["order"][ix], vc["gps_base"][ix], rep_mode, anchors=anc)
        seed_models = {}
        for sd in SEEDS:
            mod = et_fit(xf, y, seed=sd, leaf=500, sample_weight=sw)
            seed_models[sd] = mod
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = choose_from_scores(mod.predict(xv), opts_v, vc["gps_base"][ix], rep_margin)
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, mode=rep_mode, margin=rep_margin, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 5: Synchronized RGB beyond-K64 + matched & permutation controls
# ---------------------------------------------------------------------------

def _f05_rgb_slice(rgb_dict, scenarios, ix_arr, mode, perm_seed=None):
    parts = []
    for i, (s_val, ix_val) in enumerate(zip(scenarios, ix_arr)):
        # Vectorized lookup via prebuilt pos maps is faster:
        pass


def _f05_extract_rgb_for_bundle(rgb_cache, split, scenarios, ix_arr, mode, perm_seed=None):
    out = np.empty((len(scenarios), 12 if mode == "temp" else 24), dtype=np.float32)
    for s in np.unique(scenarios):
        m = scenarios == s
        c_ix, temp, still = rgb_cache[split][int(s)]
        # c_ix matches ix from design strictly in sorted order, map via searchsorted
        pos = np.searchsorted(c_ix, ix_arr[m])
        np.testing.assert_array_equal(c_ix[pos], ix_arr[m])
        t_flat = temp[pos].reshape(-1, 12)
        if mode == "temp":
            block_f = t_flat
        else:
            block_f = np.column_stack((t_flat, still[pos].reshape(-1, 12)))
        if perm_seed is not None:
            perm = np.random.default_rng(int(perm_seed) + int(s)).permutation(len(block_f))
            block_f = block_f[perm]
        out[m] = block_f
    return out


def _f05_fit_eval_gate(b_tr, rgb_cache, is_outer, pool_mode, rgb_mode, seed=218, perm_train_seed=None):
    """Fit GPS beyond-K64 action model + cross-fitted RGB gate deciding switch vs GPS."""
    n = len(b_tr["x"])
    anchors = mine_anchors(b_tr["p"], b_tr["order"], mode="original") if pool_mode == "all" else ()
    opts = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anchors, pair_rel=PAIRS)
    xf_gps = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
    rgb_f = _f05_extract_rgb_for_bundle(rgb_cache, "train", b_tr["scenarios"], b_tr["ix"], rgb_mode, perm_seed=perm_train_seed)
    bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(n)[:, None], b_tr["base"]].max(1)) <= 3.0
    y = c.outcomes(b_tr["p"], opts) - bhit[:, None]

    # Build OOF GPS beyond64 decisions inside training bundle
    if is_outer:
        groups = [b_tr["scenarios"] == sc for sc in np.unique(b_tr["scenarios"])]
    else:
        keys = np.array([f"{int(sc)}:{int(bl)}" for sc, bl in zip(b_tr["scenarios"], b_tr["blocks"])])
        uniq = np.sort(np.unique(keys))
        grp_map = {k: i % 3 for i, k in enumerate(uniq)}
        g_arr = np.array([grp_map[k] for k in keys])
        groups = [g_arr == g for g in range(3)]

    oof_gain = np.zeros(n, dtype=np.float32)
    oof_pred_best = np.zeros(n, dtype=np.float32)
    oof_chg = np.zeros(n, dtype=np.float32)
    for m_val in groups:
        m_fit = ~m_val
        anc_g = mine_anchors(b_tr["p"][m_fit], b_tr["order"][m_fit], mode="original") if pool_mode == "all" else ()
        opts_f = build_action_sets(b_tr["order"][m_fit], b_tr["base"][m_fit], single_rel=REL, fixed=anc_g, pair_rel=PAIRS)
        yf = c.outcomes(b_tr["p"][m_fit], opts_f) - bhit[m_fit, None]
        mg = et_fit(xf_gps[m_fit], yf, seed=seed, leaf=500)
        opts_v = build_action_sets(b_tr["order"][m_val], b_tr["base"][m_val], single_rel=REL, fixed=anc_g, pair_rel=PAIRS)
        pv = mg.predict(xf_gps[m_val])
        cv = choose_from_scores(pv, opts_v, b_tr["base"][m_val], 0.005)
        rv = np.arange(m_val.sum())[:, None]
        pmax_v = b_tr["p"][m_val].max(1)
        hit_v = (pmax_v - b_tr["p"][m_val][rv, cv].max(1)) <= 3.0
        oof_gain[m_val] = hit_v.astype(np.float32) - bhit[m_val].astype(np.float32)
        oof_pred_best[m_val] = np.where((opts_v != b_tr["base"][m_val][:, None, :]).any(2), pv, -np.inf).max(1)
        oof_chg[m_val] = (cv != b_tr["base"][m_val]).sum(1)

    m_gps_full = et_fit(xf_gps, y, seed=seed, leaf=500)
    gate_x = np.column_stack((xf_gps, oof_pred_best[:, None], oof_chg[:, None], rgb_f)).astype(np.float32)
    m_gate = et_fit(gate_x, oof_gain, seed=seed, leaf=200, sample_weight=scenario_weights(b_tr["scenarios"]))
    return dict(anchors=anchors, m_gps=m_gps_full, m_gate=m_gate)


def _f05_predict_gate(art, x_ev, order_ev, base_ev, rgb_ev, pool_mode):
    xf = features_b64(x_ev, order_ev, base_ev)
    opts = build_action_sets(order_ev, base_ev, single_rel=REL, fixed=art["anchors"], pair_rel=PAIRS)
    pg = art["m_gps"].predict(xf)
    c_beyond = choose_from_scores(pg, opts, base_ev, 0.005)
    best_s = np.where((opts != base_ev[:, None, :]).any(2), pg, -np.inf).max(1)
    chg = (c_beyond != base_ev).sum(1)
    gx = np.column_stack((xf, best_s[:, None], chg[:, None], rgb_ev)).astype(np.float32)
    use = art["m_gate"].predict(gx) > 0.005
    return np.where(use[:, None], c_beyond, base_ev).astype("uint8")


def run_f05(cache, val_bundle):
    rgb_cache = build_rgb_cache()
    configs = [
        ("rel_temp_direct", "rel", "temp", "direct"),
        ("all_temp_direct", "all", "temp", "direct"),
        ("rel_tempstill_direct", "rel", "tempstill", "direct"),
        ("all_tempstill_direct", "all", "tempstill", "direct"),
        ("rel_rgb_gate", "rel", "temp", "gate"),
        ("all_rgb_gate", "all", "temp", "gate"),
    ]

    inner_models = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf_gps = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf_gps))[:, None], b_tr["base"]].max(1)) <= 3.0
        anc = mine_anchors(b_tr["p"], b_tr["order"], mode="original")
        inner_models[pair] = {}
        for cname, pmode, rmode, kind in configs:
            if kind == "direct":
                fixed = anc if pmode == "all" else ()
                opts = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=fixed, pair_rel=PAIRS)
                y = c.outcomes(b_tr["p"], opts) - bhit[:, None]
                rgb_f = _f05_extract_rgb_for_bundle(rgb_cache, "train", b_tr["scenarios"], b_tr["ix"], rmode)
                mod = et_fit(np.column_stack((xf_gps, rgb_f)), y, seed=218, leaf=500)
                inner_models[pair][cname] = (fixed, mod)
            else:
                inner_models[pair][cname] = _f05_fit_eval_gate(b_tr, rgb_cache, False, pmode, rmode, seed=218)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    ctrl_picks = {ctrl: {sd: {} for sd in SEEDS} for ctrl in ("gps_matched", "rgb_shuffled_eval", "rgb_permuted_train")}

    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xf_ev = features_b64(ev["x"], ev["order"], ev["base"])
            for cname, pmode, rmode, kind in configs:
                rgb_ev = _f05_extract_rgb_for_bundle(rgb_cache, "train", ev["scenarios"], ev["ix"], rmode)
                if kind == "direct":
                    fixed, mod = inner_models[pair][cname]
                    opts_v = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=fixed, pair_rel=PAIRS)
                    pred_c = choose_from_scores(mod.predict(np.column_stack((xf_ev, rgb_ev))), opts_v, ev["base"], 0.005)
                else:
                    pred_c = _f05_predict_gate(inner_models[pair][cname], ev["x"], ev["order"], ev["base"], rgb_ev, pmode)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        _, rep_pmode, rep_rmode, rep_kind = next(x for x in configs if x[0] == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf_gps = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf_gps))[:, None], outer_b["base"]].max(1)) <= 3.0
        anc = mine_anchors(outer_b["p"], outer_b["order"], mode="original") if rep_pmode == "all" else ()

        vc = val_bundle[s]
        ix = vc["ix"]
        sc_val = np.full(len(ix), s, dtype=np.int32)
        xf_val = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        rgb_val = _f05_extract_rgb_for_bundle(rgb_cache, "val", sc_val, ix, rep_rmode)
        rgb_val_shuf = _f05_extract_rgb_for_bundle(rgb_cache, "val", sc_val, ix, rep_rmode, perm_seed=218)

        seed_models = {}
        for sd in SEEDS:
            if rep_kind == "direct":
                opts_tr = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
                y_tr = c.outcomes(outer_b["p"], opts_tr) - bhit[:, None]
                rgb_tr = _f05_extract_rgb_for_bundle(rgb_cache, "train", outer_b["scenarios"], outer_b["ix"], rep_rmode)
                rgb_tr_perm = _f05_extract_rgb_for_bundle(rgb_cache, "train", outer_b["scenarios"], outer_b["ix"], rep_rmode, perm_seed=sd)

                m_rgb = et_fit(np.column_stack((xf_gps, rgb_tr)), y_tr, seed=sd, leaf=500)
                m_gps = et_fit(xf_gps, y_tr, seed=sd, leaf=500)
                m_perm = et_fit(np.column_stack((xf_gps, rgb_tr_perm)), y_tr, seed=sd, leaf=500)
                seed_models[sd] = dict(m_rgb=m_rgb, m_gps=m_gps, m_perm=m_perm)

                opts_val = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
                for p_dict, mat in (
                    (picks_by_seed[sd], m_rgb.predict(np.column_stack((xf_val, rgb_val)))),
                    (ctrl_picks["gps_matched"][sd], m_gps.predict(xf_val)),
                    (ctrl_picks["rgb_shuffled_eval"][sd], m_rgb.predict(np.column_stack((xf_val, rgb_val_shuf)))),
                    (ctrl_picks["rgb_permuted_train"][sd], m_perm.predict(np.column_stack((xf_val, rgb_val)))),
                ):
                    full_ids = vc["gps_base"].copy()
                    full_ids[ix] = choose_from_scores(mat, opts_val, vc["gps_base"][ix], 0.005)
                    p_dict[s] = full_ids
            else:
                art_rgb = _f05_fit_eval_gate(outer_b, rgb_cache, True, rep_pmode, rep_rmode, seed=sd)
                art_perm = _f05_fit_eval_gate(outer_b, rgb_cache, True, rep_pmode, rep_rmode, seed=sd, perm_train_seed=sd)
                seed_models[sd] = dict(art_rgb=art_rgb, art_perm=art_perm)

                opts_val = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
                pred_gps_only = choose_from_scores(art_rgb["m_gps"].predict(xf_val), opts_val, vc["gps_base"][ix], 0.005)

                for p_dict, pred_ix in (
                    (picks_by_seed[sd], _f05_predict_gate(art_rgb, vc["x_long"], vc["order"][ix], vc["gps_base"][ix], rgb_val, rep_pmode)),
                    (ctrl_picks["gps_matched"][sd], pred_gps_only),
                    (ctrl_picks["rgb_shuffled_eval"][sd], _f05_predict_gate(art_rgb, vc["x_long"], vc["order"][ix], vc["gps_base"][ix], rgb_val_shuf, rep_pmode)),
                    (ctrl_picks["rgb_permuted_train"][sd], _f05_predict_gate(art_perm, vc["x_long"], vc["order"][ix], vc["gps_base"][ix], rgb_val, rep_pmode)),
                ):
                    full_ids = vc["gps_base"].copy()
                    full_ids[ix] = pred_ix
                    p_dict[s] = full_ids

        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, pmode=rep_pmode, rmode=rep_rmode, kind=rep_kind, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )

    return fold_artifacts, picks_by_seed, ctrl_picks


# ---------------------------------------------------------------------------
# Family 6: Scenario/block-weighted & loss-asymmetric targets
# ---------------------------------------------------------------------------

def _asym_target(y_act, bhit, lam):
    gain = (~bhit[:, None].astype(bool)) & (y_act > 0.5)
    loss = (bhit[:, None].astype(bool)) & (y_act < 0.5)
    return gain.astype(np.float32) - lam * loss.astype(np.float32)


def run_f06(cache, val_bundle):
    configs = [(f"{w}_lam{int(lam)}", w, lam)
               for w in ("scen_eq", "blk_eq") for lam in (1.0, 2.0, 3.0)]

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf))[:, None], b_tr["base"]].max(1)) <= 3.0
        anc = mine_anchors(b_tr["p"], b_tr["order"], mode="original")
        opts = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y_act = c.outcomes(b_tr["p"], opts)
        sw_map = {"scen_eq": scenario_weights(b_tr["scenarios"]),
                  "blk_eq": block_weights(b_tr["scenarios"], b_tr["blocks"])}
        inner_cache[pair] = {"anchors": anc}
        for cname, wmode, lam in configs:
            inner_cache[pair][cname] = et_fit(xf, _asym_target(y_act, bhit, lam), seed=218, leaf=500, sample_weight=sw_map[wmode])

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            opts_v = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=inner_cache[pair]["anchors"], pair_rel=PAIRS)
            for cname, _, _ in configs:
                pred_c = choose_from_scores(inner_cache[pair][cname].predict(xv), opts_v, ev["base"], 0.005)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        _, rep_w, rep_lam = next(x for x in configs if x[0] == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf))[:, None], outer_b["base"]].max(1)) <= 3.0
        anc = mine_anchors(outer_b["p"], outer_b["order"], mode="original")
        opts = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y_target = _asym_target(c.outcomes(outer_b["p"], opts), bhit, rep_lam)
        sw = scenario_weights(outer_b["scenarios"]) if rep_w == "scen_eq" else block_weights(outer_b["scenarios"], outer_b["blocks"])

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        opts_v = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        seed_models = {}
        for sd in SEEDS:
            mod = et_fit(xf, y_target, seed=sd, leaf=500, sample_weight=sw)
            seed_models[sd] = mod
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = choose_from_scores(mod.predict(xv), opts_v, vc["gps_base"][ix], 0.005)
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, weight_mode=rep_w, lam=rep_lam, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 7: Continuous power-deficit & soft-margin objectives
# ---------------------------------------------------------------------------

def _f07_target(p, opts, base, kind):
    pmax = p.max(1)[:, None]
    row_ix = np.arange(len(p))[:, None]
    base_gap = pmax[:, 0] - p[row_ix, base].max(1)
    act_gap = pmax - p[np.arange(len(p))[:, None, None], opts].max(2)

    if kind == "soft_T1":
        sb = 1.0 / (1.0 + np.exp(-np.clip((3.0 - base_gap), -20, 20)))
        sa = 1.0 / (1.0 + np.exp(-np.clip((3.0 - act_gap), -20, 20)))
        return (sa - sb[:, None]).astype(np.float32)
    if kind == "soft_T2":
        sb = 1.0 / (1.0 + np.exp(-np.clip((3.0 - base_gap) / 2.0, -20, 20)))
        sa = 1.0 / (1.0 + np.exp(-np.clip((3.0 - act_gap) / 2.0, -20, 20)))
        return (sa - sb[:, None]).astype(np.float32)
    if kind == "cap10":
        return (np.clip(base_gap, 0.0, 10.0)[:, None] - np.clip(act_gap, 0.0, 10.0)).astype(np.float32)
    if kind == "cap15":
        return (np.clip(base_gap, 0.0, 15.0)[:, None] - np.clip(act_gap, 0.0, 15.0)).astype(np.float32)
    if kind in ("hybrid_all", "hybrid_rel"):
        hb = (base_gap <= 3.0).astype(np.float32)
        ha = (act_gap <= 3.0).astype(np.float32)
        db = (np.clip(base_gap, 0.0, 10.0)[:, None] - np.clip(act_gap, 0.0, 10.0)) / 10.0
        return (0.5 * (ha - hb[:, None]) + 0.5 * db).astype(np.float32)
    raise ValueError(kind)


def run_f07(cache, val_bundle):
    configs = [
        ("soft_T1", "all", 0.005),
        ("soft_T2", "all", 0.005),
        ("cap10", "all", 0.15),
        ("cap15", "all", 0.25),
        ("hybrid_all", "all", 0.010),
        ("hybrid_rel", "rel", 0.010),
    ]

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], mode="original")
        opts_all = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        opts_rel = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=(), pair_rel=PAIRS)
        inner_cache[pair] = {"anchors": anc}
        for cname, pmode, _ in configs:
            opts = opts_all if pmode == "all" else opts_rel
            yt = _f07_target(b_tr["p"], opts, b_tr["base"], cname)
            inner_cache[pair][cname] = et_fit(xf, yt, seed=218, leaf=500, sample_weight=sw)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            anc = inner_cache[pair]["anchors"]
            opts_all = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
            opts_rel = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=(), pair_rel=PAIRS)
            for cname, pmode, margin in configs:
                opts_v = opts_all if pmode == "all" else opts_rel
                pred_c = choose_from_scores(inner_cache[pair][cname].predict(xv), opts_v, ev["base"], margin)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        _, rep_pmode, rep_margin = next(x for x in configs if x[0] == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], mode="original") if rep_pmode == "all" else ()
        opts = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        yt = _f07_target(outer_b["p"], opts, outer_b["base"], rep_name)

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        opts_v = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        seed_models = {}
        for sd in SEEDS:
            mod = et_fit(xf, yt, seed=sd, leaf=500, sample_weight=sw)
            seed_models[sd] = mod
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = choose_from_scores(mod.predict(xv), opts_v, vc["gps_base"][ix], rep_margin)
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, pmode=rep_pmode, margin=rep_margin, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 8: Alternative estimator classes
# ---------------------------------------------------------------------------

def _fit_mlp(X, Y, sw, seed, device):
    torch.manual_seed(seed)
    mean = X.mean(0, keepdims=True)
    std = np.maximum(X.std(0, keepdims=True), 1e-6)
    xn = torch.from_numpy(((X - mean) / std).astype(np.float32))
    yt = torch.from_numpy(Y.astype(np.float32))
    wt = torch.from_numpy(sw.astype(np.float32))

    net = nn.Sequential(
        nn.Linear(X.shape[1], 128),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, Y.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)

    g = torch.Generator().manual_seed(seed)
    n = len(xn)
    net.train()
    for _ in range(12):
        perm = torch.randperm(n, generator=g)
        for idx in perm.split(1024):
            xb = xn[idx].to(device)
            yb = yt[idx].to(device)
            wb = wt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            pred = net(xb)
            loss = (wb[:, None] * (pred - yb) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
    net.eval().cpu()
    return dict(state=net.state_dict(), mean=mean.astype(np.float32), std=std.astype(np.float32),
                in_dim=X.shape[1], out_dim=Y.shape[1])


def _predict_mlp(mlp_art, X):
    net = nn.Sequential(
        nn.Linear(mlp_art["in_dim"], 128),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, mlp_art["out_dim"]),
    )
    net.load_state_dict(mlp_art["state"])
    net.eval()
    xn = torch.from_numpy(((X - mlp_art["mean"]) / mlp_art["std"]).astype(np.float32))
    with torch.no_grad():
        return net(xn).numpy()


def _fit_ridge_poly(X, Y, sw):
    sc = StandardScaler().fit(X)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xp = poly.fit_transform(sc.transform(X))
    reg = Ridge(alpha=100.0).fit(Xp, Y, sample_weight=sw)
    return dict(sc=sc, poly=poly, reg=reg)


def _predict_ridge_poly(r_art, X):
    Xp = r_art["poly"].transform(r_art["sc"].transform(X))
    return r_art["reg"].predict(Xp)


def _fit_hgb_factorized(xf, p, order, base, anchors, sw, seed):
    y_loss, y_resc = _f03_targets(p, order, base, anchors)
    m_loss = [HistGradientBoostingRegressor(max_iter=60, max_depth=4, min_samples_leaf=200,
                                            l2_regularization=1.0, random_state=seed + j).fit(xf, y_loss[:, j], sample_weight=sw)
              for j in range(5)]
    m_resc = [HistGradientBoostingRegressor(max_iter=60, max_depth=4, min_samples_leaf=200,
                                            l2_regularization=1.0, random_state=seed + 10 + j).fit(xf, y_resc[:, j], sample_weight=sw)
              for j in range(y_resc.shape[1])]
    return dict(m_loss=m_loss, m_resc=m_resc)


def _predict_hgb_factorized(art, xf, order, base, anchors):
    pl = np.column_stack([m.predict(xf) for m in art["m_loss"]])
    pr = np.column_stack([m.predict(xf) for m in art["m_resc"]])
    return _f03_decode(pl, pr, order, base, anchors, lam=1.0, tau=0.005)


def _f08_fit_model(cname, xf, y, bundle, anchors, sw, seed, device):
    if cname == "rf_leaf500":
        return RandomForestRegressor(n_estimators=64, min_samples_leaf=500, max_features=0.75,
                                     random_state=seed, n_jobs=4).fit(xf, y, sample_weight=sw)
    if cname == "et_d12_leaf250":
        return et_fit(xf, y, seed=seed, leaf=250, n_est=128, max_depth=12, sample_weight=sw)
    if cname == "ridge_l2_100":
        return _fit_ridge_poly(xf, y, sw)
    if cname == "mlp_128_64":
        return _fit_mlp(xf, y, sw, seed=seed, device=device)
    if cname == "hgb_factorized":
        return _fit_hgb_factorized(xf, bundle["p"], bundle["order"], bundle["base"], anchors, sw, seed=seed)
    if cname == "blend_et_ridge":
        return dict(et=et_fit(xf, y, seed=seed, leaf=500, sample_weight=sw),
                    ridge=_fit_ridge_poly(xf, y, sw))
    raise ValueError(cname)


def _f08_predict_choices(cname, mod, xv, order_v, base_v, anchors):
    opts_v = build_action_sets(order_v, base_v, single_rel=REL, fixed=anchors, pair_rel=PAIRS)
    if cname in ("rf_leaf500", "et_d12_leaf250"):
        return choose_from_scores(mod.predict(xv), opts_v, base_v, 0.005)
    if cname == "ridge_l2_100":
        return choose_from_scores(_predict_ridge_poly(mod, xv), opts_v, base_v, 0.005)
    if cname == "mlp_128_64":
        return choose_from_scores(_predict_mlp(mod, xv), opts_v, base_v, 0.005)
    if cname == "hgb_factorized":
        return _predict_hgb_factorized(mod, xv, order_v, base_v, anchors)
    if cname == "blend_et_ridge":
        pred = 0.5 * mod["et"].predict(xv) + 0.5 * _predict_ridge_poly(mod["ridge"], xv)
        return choose_from_scores(pred, opts_v, base_v, 0.005)
    raise ValueError(cname)


def run_f08(cache, val_bundle):
    configs = ["rf_leaf500", "et_d12_leaf250", "ridge_l2_100", "mlp_128_64", "hgb_factorized", "blend_et_ridge"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf))[:, None], b_tr["base"]].max(1)) <= 3.0
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        opts = build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y = c.outcomes(b_tr["p"], opts) - bhit[:, None]
        inner_cache[pair] = {"anchors": anc}
        for cname in configs:
            inner_cache[pair][cname] = _f08_fit_model(cname, xf, y, b_tr, anc, sw, seed=218, device=device)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cname: [] for cname in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            anc = inner_cache[pair]["anchors"]
            for cname in configs:
                pred_c = _f08_predict_choices(cname, inner_cache[pair][cname], xv, ev["order"], ev["base"], anc)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(cn, cfg_scores[cn]) for cn in configs])

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf))[:, None], outer_b["base"]].max(1)) <= 3.0
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode="scenario_balanced")
        opts = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y = c.outcomes(outer_b["p"], opts) - bhit[:, None]

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        seed_models = {}
        for sd in SEEDS:
            mod = _f08_fit_model(rep_name, xf, y, outer_b, anc, sw, seed=sd, device=device)
            seed_models[sd] = mod
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = _f08_predict_choices(rep_name, mod, xv, vc["order"][ix], vc["gps_base"][ix], anc)
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 9: Two-stage K64-exclusion-gated conservative rescue
# ---------------------------------------------------------------------------

def _excl_flag(p, order):
    useful = (p.max(1, keepdims=True) - p) <= 3.0
    return (~np.take_along_axis(useful, order, 1).any(1)).astype(np.float32)


def run_f09(cache, val_bundle):
    configs = [(f"g{int(round(gam * 100)):02d}_{pool}", gam, pool)
               for gam in (0.08, 0.15, 0.25) for pool in ("rel", "rel_bal")]

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf))[:, None], b_tr["base"]].max(1)) <= 3.0
        sw = scenario_weights(b_tr["scenarios"])
        m_excl = et_fit(xf, _excl_flag(b_tr["p"], b_tr["order"]), seed=218, leaf=300, sample_weight=sw)
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        m_rel = et_fit(xf, c.outcomes(b_tr["p"], build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, pair_rel=PAIRS)) - bhit[:, None],
                       seed=218, leaf=500, sample_weight=sw)
        m_bal = et_fit(xf, c.outcomes(b_tr["p"], build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)) - bhit[:, None],
                       seed=218, leaf=500, sample_weight=sw)
        inner_cache[pair] = dict(m_excl=m_excl, anc=anc, rel=m_rel, rel_bal=m_bal)

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            xv = features_b64(ev["x"], ev["order"], ev["base"])
            ic = inner_cache[pair]
            p_ex = ic["m_excl"].predict(xv)
            opts_rel = build_action_sets(ev["order"], ev["base"], single_rel=REL, pair_rel=PAIRS)
            opts_bal = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=ic["anc"], pair_rel=PAIRS)
            c_rel = choose_from_scores(ic["rel"].predict(xv), opts_rel, ev["base"], 0.005)
            c_bal = choose_from_scores(ic["rel_bal"].predict(xv), opts_bal, ev["base"], 0.005)
            for cname, gam, pool in configs:
                cand = c_rel if pool == "rel" else c_bal
                pred_c = np.where((p_ex > gam)[:, None], cand, ev["base"]).astype("uint8")
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        _, rep_gam, rep_pool = next(x for x in configs if x[0] == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        xf = features_b64(outer_b["x"], outer_b["order"], outer_b["base"])
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf))[:, None], outer_b["base"]].max(1)) <= 3.0
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode="scenario_balanced") if rep_pool == "rel_bal" else ()
        opts = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y_act = c.outcomes(outer_b["p"], opts) - bhit[:, None]
        y_ex = _excl_flag(outer_b["p"], outer_b["order"])

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])
        opts_v = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        seed_models = {}
        for sd in SEEDS:
            m_ex = et_fit(xf, y_ex, seed=sd, leaf=300, sample_weight=sw)
            m_st2 = et_fit(xf, y_act, seed=sd, leaf=500, sample_weight=sw)
            seed_models[sd] = (m_ex, m_st2)
            cand = choose_from_scores(m_st2.predict(xv), opts_v, vc["gps_base"][ix], 0.005)
            pred_ix = np.where((m_ex.predict(xv) > rep_gam)[:, None], cand, vc["gps_base"][ix]).astype("uint8")
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = pred_ix
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, gamma=rep_gam, pool=rep_pool, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


# ---------------------------------------------------------------------------
# Family 10: Causal multi-horizon kinematics + sequence-reset causal EMA
# ---------------------------------------------------------------------------

def causal_multihorizon_features(scenarios: np.ndarray, ix_arr: np.ndarray, split: str) -> np.ndarray:
    """Compute 7 strictly causal multi-horizon kinematic features aligned to ix_arr (zero future access)."""
    out = np.empty((len(ix_arr), 7), dtype=np.float32)
    cache_raw = {}
    for s in np.unique(scenarios):
        s_int = int(s)
        with np.load(c.DEST / f"{split}_{s_int}.npz") as f:
            raw_gps, raw_times, raw_rows = f["gps"], f["times"], f["rows"]
        m = scenarios == s_int
        ix_s = ix_arr[m]
        assert len(raw_gps) % 187 == 0
        # k=9 (1.6s) valid for all pos >= 8
        ix9, g9, t9 = tr.histories(raw_gps, raw_times, raw_rows, 9)
        _, sh16_all = tr.trajectory(g9, t9)
        pos_9 = np.searchsorted(ix9, ix_s)
        np.testing.assert_array_equal(ix9[pos_9], ix_s)

        # k=13 (2.4s) valid for pos >= 16; fallback seamlessly to k=9 for 8 <= pos < 16
        ix13, g13, t13 = tr.histories(raw_gps, raw_times, raw_rows, 13)
        pos_13 = np.searchsorted(ix13, ix_s)
        has_24 = (pos_13 < len(ix13)) & (ix13[np.minimum(pos_13, len(ix13) - 1)] == ix_s)

        def _fit_vel_angle(g_hist, t_hist):
            dt = t_hist - t_hist.mean(1, keepdims=True)
            xy = g_hist[:, :, [0, 1, 3, 4]]
            delta = xy - xy[:, -1:]
            vel = (delta * dt[:, :, None]).sum(1) / (dt ** 2).sum(1)[:, None]
            rel = xy[:, -1, :2] - xy[:, -1, 2:] + 0.5 * (vel[:, :2] - vel[:, 2:])
            head = np.arctan2(vel[:, 0], vel[:, 1])
            bear = np.arctan2(rel[:, 0], rel[:, 1])
            rng = np.linalg.norm(xy[:, :, :2] - xy[:, :, 2:], axis=2)
            rtrend = (rng[:, -1] - rng[:, 0]) * 111195.0 / np.maximum(t_hist[:, -1] - t_hist[:, 0], 1e-4)
            return head, head - bear, np.linalg.norm(vel[:, :2], axis=1) * 111195.0, rtrend

        h08, a08, sp08, _ = _fit_vel_angle(raw_gps[ix_s], raw_times[ix_s])
        h16, a16, sp16, rt16 = _fit_vel_angle(g9[pos_9], t9[pos_9])

        h24, a24, rt24 = h16.copy(), a16.copy(), rt16.copy()
        if has_24.any():
            p24 = pos_13[has_24]
            h24_sub, a24_sub, _, rt24_sub = _fit_vel_angle(g13[p24], t13[p24])
            h24[has_24], a24[has_24], rt24[has_24] = h24_sub, a24_sub, rt24_sub

        # Causal 5-step rolling std of shift_16 within each 187-window sequence
        nseq = len(raw_gps) // 187
        sh_grid = np.zeros((nseq, 187), dtype=np.float64)
        sh_grid.ravel()[ix9] = sh16_all
        roll_std = np.zeros_like(sh_grid)
        for col in range(8, 187):
            left = max(8, col - 4)
            roll_std[:, col] = sh_grid[:, left:col + 1].std(axis=1)
        r_std_s = roll_std.ravel()[ix_s]

        d08_16 = h08 - h16
        d16_24 = a16 - a24
        feats_s = np.column_stack((
            np.sin(d08_16), np.cos(d08_16),
            np.sin(d16_24), np.cos(d16_24),
            sp08 - sp16,
            rt24,
            r_std_s,
        )).astype(np.float32)
        assert np.isfinite(feats_s).all()
        out[m] = feats_s
    return out


def causal_sequence_ema(scores: np.ndarray, scenarios: np.ndarray, ix_arr: np.ndarray, alpha: float) -> np.ndarray:
    """Apply strictly causal sequence-reset EMA over predicted gain scores within each 187-window sequence."""
    if alpha >= 0.999999:
        return scores
    out = scores.copy()
    for s in np.unique(scenarios):
        m = scenarios == s
        sc_idx = np.flatnonzero(m)
        ix_s = ix_arr[sc_idx]
        seq_ids = ix_s // 187
        for sq in np.unique(seq_ids):
            pos = sc_idx[seq_ids == sq]
            # Sort chronologically by ix_arr inside sequence
            order = np.argsort(ix_arr[pos])
            seq_pos = pos[order]
            acc = out[seq_pos[0]].copy()
            for r in seq_pos[1:]:
                acc = alpha * out[r] + (1.0 - alpha) * acc
                out[r] = acc
    return out


def run_f10(cache, val_bundle):
    configs = [(f"ema{int(round(a * 100)):03d}_{pool}", a, pool)
               for a in (1.0, 0.5, 0.25) for pool in ("rel", "rel_bal")]

    # Precompute causal multi-horizon features once for inner pairs and validation
    mh_inner = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        mh_inner[pair] = causal_multihorizon_features(b_tr["scenarios"], b_tr["ix"], "train")

    inner_cache = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        xf = np.column_stack((features_b64(b_tr["x"], b_tr["order"], b_tr["base"]), mh_inner[pair]))
        bhit = (b_tr["p"].max(1) - b_tr["p"][np.arange(len(xf))[:, None], b_tr["base"]].max(1)) <= 3.0
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        m_rel = et_fit(xf, c.outcomes(b_tr["p"], build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, pair_rel=PAIRS)) - bhit[:, None],
                       seed=218, leaf=500, sample_weight=sw)
        m_bal = et_fit(xf, c.outcomes(b_tr["p"], build_action_sets(b_tr["order"], b_tr["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)) - bhit[:, None],
                       seed=218, leaf=500, sample_weight=sw)
        inner_cache[pair] = dict(anc=anc, rel=m_rel, rel_bal=m_bal)

    mh_val = {s: causal_multihorizon_features(np.full(len(val_bundle[s]["ix"]), s, dtype=np.int32), val_bundle[s]["ix"], "val")
              for s in c.SCENARIOS}

    fold_artifacts = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in configs}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            mh_ev = causal_multihorizon_features(ev["scenarios"], ev["ix"], "train")
            xv = np.column_stack((features_b64(ev["x"], ev["order"], ev["base"]), mh_ev))
            ic = inner_cache[pair]
            raw_rel = ic["rel"].predict(xv)
            raw_bal = ic["rel_bal"].predict(xv)
            opts_rel = build_action_sets(ev["order"], ev["base"], single_rel=REL, pair_rel=PAIRS)
            opts_bal = build_action_sets(ev["order"], ev["base"], single_rel=REL, fixed=ic["anc"], pair_rel=PAIRS)
            for cname, alpha, pool in configs:
                raw_s = raw_rel if pool == "rel" else raw_bal
                opts_v = opts_rel if pool == "rel" else opts_bal
                sm_s = causal_sequence_ema(raw_s, ev["scenarios"], ev["ix"], alpha)
                pred_c = choose_from_scores(sm_s, opts_v, ev["base"], 0.005)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(c_[0], cfg_scores[c_[0]]) for c_ in configs])
        _, rep_alpha, rep_pool = next(x for x in configs if x[0] == rep_name)

        outer_b = assemble_outer_parts(cache["outer"], ids)
        mh_tr = causal_multihorizon_features(outer_b["scenarios"], outer_b["ix"], "train")
        xf = np.column_stack((features_b64(outer_b["x"], outer_b["order"], outer_b["base"]), mh_tr))
        bhit = (outer_b["p"].max(1) - outer_b["p"][np.arange(len(xf))[:, None], outer_b["base"]].max(1)) <= 3.0
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"], outer_b["blocks"], mode="scenario_balanced") if rep_pool == "rel_bal" else ()
        opts = build_action_sets(outer_b["order"], outer_b["base"], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        y = c.outcomes(outer_b["p"], opts) - bhit[:, None]

        vc = val_bundle[s]
        ix = vc["ix"]
        xv = np.column_stack((features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix]), mh_val[s]))
        opts_v = build_action_sets(vc["order"][ix], vc["gps_base"][ix], single_rel=REL, fixed=anc, pair_rel=PAIRS)
        sc_val = np.full(len(ix), s, dtype=np.int32)
        seed_models = {}
        for sd in SEEDS:
            mod = et_fit(xf, y, seed=sd, leaf=500, sample_weight=sw)
            seed_models[sd] = mod
            sm_val = causal_sequence_ema(mod.predict(xv), sc_val, ix, rep_alpha)
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = choose_from_scores(sm_val, opts_v, vc["gps_base"][ix], 0.005)
            picks_by_seed[sd][s] = full_ids
        fold_artifacts[s] = dict(
            meta=dict(train=ids, representative=rep_name, alpha=rep_alpha, pool=rep_pool, anchors=anc, inner_table=inner_tbl),
            model_obj=dict(anchors=anc, seed_models=seed_models),
        )
    return fold_artifacts, picks_by_seed


RUNNERS = {
    "f01_context_switch": run_f01,
    "f02_balanced_anchors": run_f02,
    "f03_slot_risk": run_f03,
    "f04_panel_candidates": run_f04,
    "f05_rgb_beyond64": run_f05,
    "f06_weighted_asymmetric": run_f06,
    "f07_power_deficit": run_f07,
    "f08_model_classes": run_f08,
    "f09_exclusion_gated": run_f09,
    "f10_causal_multihorizon_ema": run_f10,
}


def run_family(name: str, cache: dict, val_bundle: dict, standing_ref: dict, ref_picks: dict,
               src_hashes: dict, force: bool = False) -> tuple[dict, dict, dict]:
    fdir = OUT_ROOT / name
    fdir.mkdir(parents=True, exist_ok=True)
    summary_path = fdir / "summary.csv"
    freeze_path = fdir / "freeze.json"

    t0 = time.monotonic()
    update_status(active_job=f"running_{name}")
    print(f"\n=== Running {name} ===", flush=True)
    res = RUNNERS[name](cache, val_bundle)
    if name == "f05_rgb_beyond64":
        fold_artifacts, picks_by_seed, ctrl_picks = res
    else:
        fold_artifacts, picks_by_seed = res
        ctrl_picks = None

    fold_hashes = {}
    for s in c.SCENARIOS:
        art = fold_artifacts[s]
        jpath = fdir / f"fold{s}.joblib"
        atomic_joblib_dump(art["model_obj"], jpath)
        meta = dict(art["meta"], sha256=c.digest(jpath))
        mpath = fdir / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)

        # Save per-seed 5-beam validation choices cleanly
        for sd in SEEDS:
            np.savez(fdir / f"choices{s}_seed{sd}.npz", primary=picks_by_seed[sd][s])

    atomic_write_text(freeze_path, json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ev = evaluate_multiseed_picks(picks_by_seed, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label=name)
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    passed, reasons = passes_operational_rule(agg)
    agg["op_pass"] = bool(passed)
    agg["op_reasons"] = "; ".join(reasons) if reasons else "PASS"

    sum_rows = [agg]
    seed_frames = [ev["seed_df"]]
    blk_frames = [ev["blocks"]]
    if ctrl_picks:
        for cname, c_seeds in ctrl_picks.items():
            cev = evaluate_multiseed_picks(c_seeds, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label=f"{name}__{cname}")
            cagg = cev["summary"]
            cagg["elapsed_sec"] = agg["elapsed_sec"]
            c_pass, c_reas = passes_operational_rule(cagg)
            cagg["op_pass"] = bool(c_pass)
            cagg["op_reasons"] = "; ".join(c_reas) if c_reas else "PASS"
            sum_rows.append(cagg)
            seed_frames.append(cev["seed_df"])
            blk_frames.append(cev["blocks"])

    pd.DataFrame(sum_rows).to_csv(summary_path, index=False)
    pd.concat(seed_frames, ignore_index=True).to_csv(fdir / "seeds.csv", index=False)
    pd.concat(blk_frames, ignore_index=True).to_csv(fdir / "blocks.csv", index=False)

    print(
        f"[{name}] macro={agg['macro']:.5f}% (std={agg['macro_std']:.4f}) | "
        f"vs GPS={agg['delta_gps_pp']:+.4f} pp | vs Ref={agg['delta_ref_pp']:+.4f} pp | "
        f"LOSO_min={agg['loso_ref_min']:+.4f} pp | loss={agg['loss_db']:.4f} dB | "
        f"op={'PASS' if passed else 'MISS'} ({agg['op_reasons']}) | {agg['elapsed_sec']}s",
        flush=True,
    )
    if passed:
        standing_ref = {
            "name": name,
            "macro": agg["macro"],
            "loss_db": agg["loss_db"],
            "scenarios": {s: agg[f"s{s}"] for s in c.SCENARIOS},
        }
        # Recompute seed-218 representative picks as new ref_picks if needed for subsequent deltas,
        # OR use seed-218 of winning family (note INITIAL_REF is 1-seed beyond64/primary).
        ref_picks = picks_by_seed[218]
    return agg, standing_ref, ref_picks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="*", default=FAMILY_ORDER)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cache = build_crossfit_cache()
    val_bundle = load_val_bundle(verify_stage44=True)
    src_hashes = {**study_sources(), "families_script": c.digest(Path(__file__).resolve())}

    standing_ref = dict(INITIAL_REF)
    ref_picks = load_primary_ref_picks()["primary"]
    ledger_path = OUT_ROOT / "family_ledger.csv"

    ledger_rows = []
    consec_misses = 0
    total_families = 0

    for fname in args.families:
        agg, standing_ref, ref_picks = run_family(fname, cache, val_bundle, standing_ref, ref_picks, src_hashes)
        total_families += 1
        if agg["op_pass"]:
            consec_misses = 0
        else:
            consec_misses += 1
        row = dict(agg)
        row["standing_ref_after"] = standing_ref["name"]
        row["consecutive_misses"] = consec_misses
        row["total_families"] = total_families
        ledger_rows.append(row)
        pd.DataFrame(ledger_rows).to_csv(ledger_path, index=False)
        update_status(
            active_job=f"completed_{fname}",
            total_families_completed=total_families,
            consecutive_misses=consec_misses,
            standing_reference=standing_ref,
        )

    print("\n=== Study V2 All Requested Families Complete ===")
    print(pd.DataFrame(ledger_rows)[["method", "s36", "s37", "s38", "s39", "macro", "delta_gps_pp", "delta_ref_pp", "loso_ref_min", "loss_db", "op_pass", "consecutive_misses"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
