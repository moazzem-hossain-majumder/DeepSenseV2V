"""Family 15: Power-Weighted Anchors + Multi-Horizon Causal Features + Causal Sequence EMA."""
import json
from itertools import combinations
from pathlib import Path
import time
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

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
from src.study_v2_families import (
    causal_multihorizon_features,
    causal_sequence_ema,
    choose_from_scores,
    scenario_weights,
)
from src.study_v3_f11 import f11_build_action_sets, fit_f11_models, predict_f11_components, score_action_matrix
from src.study_v3_f14_power import CAP_DB, fit_f14_models, predict_f14_components, inner_score_power, select_power_representative
from src.study_v4_common import PROTOCOL_V4, V4_ROOT, evaluate_against_champion, load_f14_picks

OUT = V4_ROOT / "f15_power_anchors_multihorizon"

CONFIGS = [
    ("pw_w50_ex15_ema100", 0.50, 1.5, "excl", 0.15, 1.00),
    ("pw_w65_ex15_ema100", 0.65, 1.5, "excl", 0.15, 1.00),
    ("pw_w65_ex15_ema070", 0.65, 1.5, "excl", 0.15, 0.70),
    ("pw_w65_ex15_ema045", 0.65, 1.5, "excl", 0.15, 0.45),
    ("pw_w65_db15_ema070", 0.65, 1.5, "db", 1.5, 0.70),
    ("pw_w80_ex15_ema070", 0.80, 1.5, "excl", 0.15, 0.70),
]


def mine_power_anchors(p: np.ndarray, order: np.ndarray, scenarios: np.ndarray, k_picks: int = 8) -> list[int]:
    """Greedy cover maximizing scenario-balanced capped dB saved beyond K64."""
    pmax = p.max(1, keepdims=True)
    gap_all = np.clip(pmax - p, 0.0, CAP_DB)
    gap_k64 = np.take_along_axis(gap_all, order, 1).min(1)
    excl = gap_k64 > 3.0
    if not excl.any():
        return list(range(k_picks))

    w = scenario_weights(scenarios[excl])
    cur_gap = gap_k64[excl].copy()
    cand_gaps = gap_all[excl]

    picks = []
    for _ in range(k_picks):
        saved = np.maximum(0.0, cur_gap[:, None] - cand_gaps)
        scores = w @ saved
        for p_idx in picks:
            scores[p_idx] = -1.0
        j = int(scores.argmax())
        picks.append(j)
        cur_gap = np.minimum(cur_gap, cand_gaps[:, j])
    return picks


def decode_f15(bin_comp, db_comp, cfg, order, base, anchors, scenarios, ix):
    _, w_db, lam, gate_kind, gate_thr, alpha = cfg
    opts = f11_build_action_sets(order, base, anchors)

    bin_mat = score_action_matrix(bin_comp, "blend", order, base, anchors, lam=1.5)
    db_proxy = dict(hl=db_comp["hl_db"], hr=db_comp["hr_db"], el=db_comp["el_db"], er=db_comp["er_db"])
    db_mat = score_action_matrix(db_proxy, "blend", order, base, anchors, lam=lam) / CAP_DB
    joint = (1.0 - w_db) * bin_mat + w_db * db_mat

    if alpha < 0.999:
        joint = causal_sequence_ema(joint, scenarios, ix, alpha)

    cand = choose_from_scores(joint, opts, base, 0.005)
    gate = (bin_comp["ex"] > gate_thr) if gate_kind == "excl" else (db_comp["k64_db"] > gate_thr)
    return np.where(gate[:, None], cand, base).astype("uint8")


def _fit_both(xf, p, order, base, anc, sw, seed):
    bmod = fit_f11_models(xf, p, order, base, anc, sw, seed=seed)
    dmod = fit_f14_models(xf, p, order, base, anc, sw, seed=seed + 500)
    return bmod, dmod


def run_f15(cache: dict, val_bundle: dict, champ_picks: dict, champ_name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v4_f15")
    src_hashes = {
        **study_sources(),
        "protocol_v4": c.digest(PROTOCOL_V4),
        "f15_script": c.digest(Path(__file__).resolve()),
    }

    mh_val = {s: causal_multihorizon_features(np.full(len(val_bundle[s]["ix"]), s, dtype=np.int32), val_bundle[s]["ix"], "val")
              for s in c.SCENARIOS}

    inner_preds = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        mh_tr = causal_multihorizon_features(b_tr["scenarios"], b_tr["ix"], "train")
        xf = np.column_stack((features_b64(b_tr["x"], b_tr["order"], b_tr["base"]), mh_tr)).astype(np.float32)
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_power_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"])
        bmod, dmod = _fit_both(xf, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, seed=218)

        inner_preds[pair] = {}
        for held in c.SCENARIOS:
            if held in pair:
                continue
            ev = cache["outer"][pair][held]
            mh_ev = causal_multihorizon_features(ev["scenarios"], ev["ix"], "train")
            xv = np.column_stack((features_b64(ev["x"], ev["order"], ev["base"]), mh_ev)).astype(np.float32)
            inner_preds[pair][held] = dict(
                anc=anc,
                bin=predict_f11_components(bmod, xv),
                db=predict_f14_components(dmod, xv),
            )
        print(f"F15 inner pair {pair} fitted ({time.monotonic() - t0:.1f}s)", flush=True)

    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            pk = inner_preds[pair][held]
            for cfg in CONFIGS:
                pred_c = decode_f15(pk["bin"], pk["db"], cfg, ev["order"], ev["base"], pk["anc"], ev["scenarios"], ev["ix"])
                cfg_scores[cfg[0]].append(inner_score_power(ev["p"], pred_c))

        rep_name, inner_tbl = select_power_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        rep_cfg = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)

        parts = [cache["outer"][tuple(k for k in ids if k != w)][w] for w in ids]
        outer_b = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
        mh_tr = causal_multihorizon_features(outer_b["scenarios"], outer_b["ix"], "train")
        xf = np.column_stack((features_b64(outer_b["x"], outer_b["order"], outer_b["base"]), mh_tr)).astype(np.float32)
        sw = scenario_weights(outer_b["scenarios"])
        anc = mine_power_anchors(outer_b["p"], outer_b["order"], outer_b["scenarios"])

        vc = val_bundle[s]
        ix = vc["ix"]
        sc_val = np.full(len(ix), s, dtype=np.int32)
        xv = np.column_stack((features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix]), mh_val[s])).astype(np.float32)

        seed_models = {}
        for sd in SEEDS:
            bmod, dmod = _fit_both(xf, outer_b["p"], outer_b["order"], outer_b["base"], anc, sw, seed=sd)
            seed_models[sd] = dict(bmod=bmod, dmod=dmod)
            bcomp = predict_f11_components(bmod, xv)
            dcomp = predict_f14_components(dmod, xv)
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_f15(bcomp, dcomp, rep_cfg, vc["order"][ix], vc["gps_base"][ix], anc, sc_val, ix)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)

        jpath = OUT / f"fold{s}.joblib"
        atomic_joblib_dump(dict(anchors=anc, seed_models=seed_models), jpath)
        meta = dict(
            train=ids, representative=rep_name, anchors=anc,
            config=dict(w_db=rep_cfg[1], lam=rep_cfg[2], gate_kind=rep_cfg[3], gate_thr=rep_cfg[4], ema_alpha=rep_cfg[5]),
            inner_table=inner_tbl, sha256=c.digest(jpath),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F15 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ev = evaluate_against_champion(picks_by_seed, val_bundle, champ_picks, champ_name, "f15_power_anchors_multihorizon")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    pd.DataFrame([agg]).to_csv(OUT / "summary.csv", index=False)
    ev["seed_df"].to_csv(OUT / "seeds.csv", index=False)
    print(
        f"\n[f15] 3dB={agg['hit_3db']:.4f}% | 1dB={agg['hit_1db']:.4f}% | APL={agg['apl_db']:.4f} dB | "
        f"vs {champ_name}: d3={agg['delta_3db_vs_C']:+.4f}, dAPL={agg['delta_apl_vs_C']:+.4f} CI[{agg['apl_C_lo']:+.4f},{agg['apl_C_hi']:+.4f}] | "
        f"verdict={'WIN' if agg['v4_win'] else 'MISS'} ({agg['elapsed_sec']}s)",
        flush=True,
    )
    return agg, picks_by_seed


if __name__ == "__main__":
    cache = build_crossfit_cache()
    vb = load_val_bundle(verify_stage44=True)
    run_f15(cache, vb, load_f14_picks(), "f14_power_aware_f11")
