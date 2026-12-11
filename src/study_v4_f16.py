"""Family 16: Exact joint 5-beam set utility + deeper regularized ExtraTrees & HGB (squared & L1/MAE)."""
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
    load_val_bundle,
    study_sources,
    update_status,
)
from src.study_v2_families import causal_multihorizon_features, choose_from_scores, mine_anchors, scenario_weights
from src.study_v3_f11 import OUT as F11_OUT, f11_build_action_sets, f11_candidates, score_action_matrix
from src.study_v3_f14_power import CAP_DB, fit_f14_models, predict_f14_components, inner_score_power, select_power_representative
from src.study_v4_common import PROTOCOL_V4, V4_ROOT, evaluate_against_champion, load_f14_picks

OUT = V4_ROOT / "f16_exact_set_db_huber"

CONFIGS = [
    ("exact_et128_w65_ex15", "exact_et", "excl", 0.15),
    ("exact_et128_1db_ex15", "exact_et_1db", "excl", 0.15),
    ("deep_hgb_sq_ex15", "deep_hgb_sq", "excl", 0.15),
    ("deep_hgb_sq_ex12", "deep_hgb_sq", "excl", 0.12),
    ("deep_hgb_l1_ex15", "deep_hgb_l1", "excl", 0.15),
    ("deep_blend_dbgate15", "deep_blend", "db", 1.5),
]


def exact_set_targets(p, opts, base):
    """Exact 173-action joint 5-beam targets: 65% dB saved + 35% 3dB gain, plus 1dB bonus variant."""
    n = len(p)
    r1 = np.arange(n)
    pmax = p.max(1)
    gap_base = pmax - p[r1[:, None], base].max(1)
    gap_opts = pmax[:, None] - p[r1[:, None, None], opts.astype(np.int64)].max(2)

    hit3_b = (gap_base <= 3.0).astype(np.float32)[:, None]
    hit3_a = (gap_opts <= 3.0).astype(np.float32)
    hit1_b = (gap_base <= 1.0).astype(np.float32)[:, None]
    hit1_a = (gap_opts <= 1.0).astype(np.float32)

    db_saved = (np.clip(gap_base, 0.0, CAP_DB)[:, None] - np.clip(gap_opts, 0.0, CAP_DB)) / CAP_DB
    y_main = (0.35 * (hit3_a - hit3_b) + 0.65 * db_saved).astype(np.float32)
    y_1db = (y_main + 0.15 * (hit1_a - hit1_b)).astype(np.float32)
    return y_main, y_1db


def _fit_deep_hgb(xf, y_col, sw, loss_fn, seed_val):
    return HistGradientBoostingRegressor(
        loss=loss_fn,
        max_iter=120, max_depth=5, min_samples_leaf=150,
        l2_regularization=5.0, learning_rate=0.06,
        random_state=seed_val,
    ).fit(xf, y_col, sample_weight=sw)


def fit_f16_bundle(xf, p, order, base, anchors, sw, seed):
    opts = f11_build_action_sets(order, base, anchors)
    y_main, y_1db = exact_set_targets(p, opts, base)

    et_main = ExtraTreesRegressor(
        n_estimators=128, max_depth=14, min_samples_leaf=250, max_features=0.75, random_state=seed, n_jobs=10,
    ).fit(xf, y_main, sample_weight=sw)
    et_1db = ExtraTreesRegressor(
        n_estimators=128, max_depth=14, min_samples_leaf=250, max_features=0.75, random_state=seed + 10, n_jobs=10,
    ).fit(xf, y_1db, sample_weight=sw)

    # Deeper factorized HGB (32 singles + 13 pairs = 45 rescue + 5 slot loss)
    from src.study_v3_f14_power import f14_db_targets
    y_loss_db, y_resc_db, y_k64_db = f14_db_targets(p, order, base, anchors)

    hgb_sq_l = Parallel(n_jobs=10)(delayed(_fit_deep_hgb)(xf, y_loss_db[:, j], sw, "squared_error", seed + j) for j in range(5))
    hgb_sq_r = Parallel(n_jobs=10)(delayed(_fit_deep_hgb)(xf, y_resc_db[:, j], sw, "squared_error", seed + 10 + j) for j in range(45))

    # Heavy-tail L1 (absolute_error) rescue/loss
    hgb_l1_l = Parallel(n_jobs=10)(delayed(_fit_deep_hgb)(xf, y_loss_db[:, j], sw, "absolute_error", seed + 100 + j) for j in range(5))
    hgb_l1_r = Parallel(n_jobs=10)(delayed(_fit_deep_hgb)(xf, y_resc_db[:, j], sw, "absolute_error", seed + 110 + j) for j in range(45))

    return dict(et_main=et_main, et_1db=et_1db, hgb_sq_l=hgb_sq_l, hgb_sq_r=hgb_sq_r, hgb_l1_l=hgb_l1_l, hgb_l1_r=hgb_l1_r)


def predict_f16_components(mod, xv):
    return dict(
        et_main=mod["et_main"].predict(xv).astype(np.float32),
        et_1db=mod["et_1db"].predict(xv).astype(np.float32),
        sq_l=np.column_stack([m.predict(xv) for m in mod["hgb_sq_l"]]).astype(np.float32),
        sq_r=np.column_stack([m.predict(xv) for m in mod["hgb_sq_r"]]).astype(np.float32),
        l1_l=np.column_stack([m.predict(xv) for m in mod["hgb_l1_l"]]).astype(np.float32),
        l1_r=np.column_stack([m.predict(xv) for m in mod["hgb_l1_r"]]).astype(np.float32),
    )


def _factorized_to_matrix(pl, pr, order, base, lam=1.5):
    n = len(base)
    scores = np.empty((n, 5 * 32 + 13), dtype=np.float64)
    for b_idx in range(32):
        for slot in range(5):
            scores[:, 5 * b_idx + slot] = pr[:, b_idx] - lam * pl[:, slot]
    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]
    row_ix = np.arange(n)
    far_loss = pl[row_ix, far[:, 0]] + pl[row_ix, far[:, 1]]
    for p_idx in range(13):
        scores[:, 160 + p_idx] = pr[:, 32 + p_idx] - lam * far_loss
    return scores / CAP_DB


def decode_f16(comp16, bin11, db14, cfg, order, base, anchors):
    _, kind, gate_kind, gate_thr = cfg
    opts = f11_build_action_sets(order, base, anchors)
    bin_mat = score_action_matrix(bin11, "blend", order, base, anchors, lam=1.5)

    if kind == "exact_et":
        mat = comp16["et_main"]
    elif kind == "exact_et_1db":
        mat = comp16["et_1db"]
    elif kind == "deep_hgb_sq":
        mat = 0.35 * bin_mat + 0.65 * _factorized_to_matrix(comp16["sq_l"], comp16["sq_r"], order, base)
    elif kind == "deep_hgb_l1":
        mat = 0.35 * bin_mat + 0.65 * _factorized_to_matrix(comp16["l1_l"], comp16["l1_r"], order, base)
    elif kind == "deep_blend":
        sq_m = _factorized_to_matrix(comp16["sq_l"], comp16["sq_r"], order, base)
        mat = 0.45 * comp16["et_main"] + 0.35 * sq_m + 0.20 * bin_mat
    else:
        raise ValueError(kind)

    cand = choose_from_scores(mat, opts, base, 0.005)
    gate = (bin11["ex"] > gate_thr) if gate_kind == "excl" else (db14["k64_db"] > gate_thr)
    return np.where(gate[:, None], cand, base).astype("uint8")


def run_f16(cache: dict, val_bundle: dict, champ_picks: dict, champ_name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v4_f16")
    f11_comps = joblib.load(F11_OUT / "f11_cached_comps.joblib")
    f14_out = ROOT / "results/study_v3/f14_power_aware_f11"
    src_hashes = {
        **study_sources(),
        "protocol_v4": c.digest(PROTOCOL_V4),
        "f16_script": c.digest(Path(__file__).resolve()),
    }

    mh_val = {s: causal_multihorizon_features(np.full(len(val_bundle[s]["ix"]), s, dtype=np.int32), val_bundle[s]["ix"], "val")
              for s in c.SCENARIOS}

    # Build inner predictions for f14 continuous gate + f16 deep models
    inner_preds = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        mh_tr = causal_multihorizon_features(b_tr["scenarios"], b_tr["ix"], "train")
        xf33 = np.column_stack((features_b64(b_tr["x"], b_tr["order"], b_tr["base"]), mh_tr)).astype(np.float32)
        xf26 = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")
        m16 = fit_f16_bundle(xf33, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, seed=218)
        m14 = fit_f14_models(xf26, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, seed=218)

        inner_preds[pair] = {}
        for held in c.SCENARIOS:
            if held in pair:
                continue
            ev = cache["outer"][pair][held]
            mh_ev = causal_multihorizon_features(ev["scenarios"], ev["ix"], "train")
            xv33 = np.column_stack((features_b64(ev["x"], ev["order"], ev["base"]), mh_ev)).astype(np.float32)
            xv26 = features_b64(ev["x"], ev["order"], ev["base"])
            inner_preds[pair][held] = dict(
                anc=anc,
                c16=predict_f16_components(m16, xv33),
                c14=predict_f14_components(m14, xv26),
            )
        print(f"F16 inner pair {pair} fitted ({time.monotonic() - t0:.1f}s)", flush=True)

    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            pk = inner_preds[pair][held]
            bin11 = f11_comps["inner"][pair][held]["comp"]
            for cfg in CONFIGS:
                pred_c = decode_f16(pk["c16"], bin11, pk["c14"], cfg, ev["order"], ev["base"], pk["anc"])
                cfg_scores[cfg[0]].append(inner_score_power(ev["p"], pred_c))

        rep_name, inner_tbl = select_power_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        rep_cfg = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)

        parts = [cache["outer"][tuple(k for k in ids if k != w)][w] for w in ids]
        outer_b = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
        mh_tr = causal_multihorizon_features(outer_b["scenarios"], outer_b["ix"], "train")
        xf33 = np.column_stack((features_b64(outer_b["x"], outer_b["order"], outer_b["base"]), mh_tr)).astype(np.float32)
        sw = scenario_weights(outer_b["scenarios"])
        f11_meta = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
        anc = f11_meta["anchors"]
        f14_art = joblib.load(f14_out / f"fold{s}.joblib")

        vc = val_bundle[s]
        ix = vc["ix"]
        xv33 = np.column_stack((features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix]), mh_val[s])).astype(np.float32)
        xv26 = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])

        seed_models = {}
        for sd in SEEDS:
            mod16 = fit_f16_bundle(xf33, outer_b["p"], outer_b["order"], outer_b["base"], anc, sw, seed=sd)
            seed_models[sd] = mod16
            c16 = predict_f16_components(mod16, xv33)
            c14 = predict_f14_components(f14_art["seed_models"][sd], xv26)
            bin11 = f11_comps["val"][s][sd]
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_f16(c16, bin11, c14, rep_cfg, vc["order"][ix], vc["gps_base"][ix], anc)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)

        jpath = OUT / f"fold{s}.joblib"
        atomic_joblib_dump(dict(anchors=anc, seed_models=seed_models), jpath)
        meta = dict(
            train=ids, representative=rep_name, anchors=anc,
            config=dict(kind=rep_cfg[1], gate_kind=rep_cfg[2], gate_thr=rep_cfg[3]),
            inner_table=inner_tbl, sha256=c.digest(jpath),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F16 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ev = evaluate_against_champion(picks_by_seed, val_bundle, champ_picks, champ_name, "f16_exact_set_db_huber")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    pd.DataFrame([agg]).to_csv(OUT / "summary.csv", index=False)
    ev["seed_df"].to_csv(OUT / "seeds.csv", index=False)
    print(
        f"\n[f16] 3dB={agg['hit_3db']:.4f}% | 1dB={agg['hit_1db']:.4f}% | APL={agg['apl_db']:.4f} dB | "
        f"vs {champ_name}: d3={agg['delta_3db_vs_C']:+.4f}, dAPL={agg['delta_apl_vs_C']:+.4f} CI[{agg['apl_C_lo']:+.4f},{agg['apl_C_hi']:+.4f}] | "
        f"verdict={'WIN' if agg['v4_win'] else 'MISS'} ({agg['elapsed_sec']}s)",
        flush=True,
    )
    return agg, picks_by_seed


if __name__ == "__main__":
    cache = build_crossfit_cache()
    vb = load_val_bundle(verify_stage44=True)
    run_f16(cache, vb, load_f14_picks(), "f14_power_aware_f11")
