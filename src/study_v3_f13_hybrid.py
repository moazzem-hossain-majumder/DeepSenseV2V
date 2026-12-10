"""Family 13 (Hybrid Tree + GPU Neural Synthesis): Combine frozen F11 factorized HGB/ET scores with frozen F12 PanelMixNet mixtures."""
import json
from itertools import combinations
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch

from src.beyond64 import c
from src.study_v2_common import (
    ROOT,
    SEEDS,
    atomic_write_text,
    build_crossfit_cache,
    evaluate_multiseed_picks,
    load_primary_ref_picks,
    load_val_bundle,
    passes_operational_rule,
    study_sources,
    update_status,
)
from src.study_v2_families import score_inner_predictions, select_representative
from src.study_v3_f11 import (
    OUT as F11_OUT,
    f11_build_action_sets,
    f11_candidates,
    score_action_matrix,
)
from src.study_v3_f12_gpu import (
    OUT as F12_OUT,
    eval_set_utility,
    submodular_greedy_swap,
)

OUT = ROOT / "results/study_v3/f13_gpu_hybrid_ensemble"
PROTOCOL_V3 = ROOT / "paper/STUDY_V3_GPU_SYNTHESIS.md"

CONFIGS = [
    ("submod_w25", "submod_blend", 0.25),
    ("submod_w50", "submod_blend", 0.50),
    ("submod_w75", "submod_blend", 0.75),
    ("shift9_w25", "shift9_anchored_blend", 0.25),
    ("shift9_w50", "shift9_anchored_blend", 0.50),
    ("shift9_w75", "shift9_anchored_blend", 0.75),
]


def f11_to_256_beam_probs(comp: dict, p_neural_marg: np.ndarray, order: np.ndarray, base: np.ndarray, anchors: list[int]) -> np.ndarray:
    """Convert F11 slot-loss and rescue predictions into a calibrated 256-beam rescue/retention probability vector."""
    n = len(base)
    probs = p_neural_marg.copy()
    pl = 0.5 * comp["hl"] + 0.5 * comp["el"]  # (N, 5) slot loss
    pr = 0.5 * comp["hr"] + 0.5 * comp["er"]  # (N, 45) rescue gain
    ex = comp["ex"]  # (N,) P(K64 exclusion)

    # Retention estimate for existing 5 GPS beams
    p_base_retain = np.clip(0.50 + 0.45 * pl - 0.35 * ex[:, None], 0.02, 0.99)
    rows = np.arange(n)[:, None]
    probs[rows, base] = np.maximum(probs[rows, base], p_base_retain)

    # Single candidate rescues (32 candidates) + Pair candidate rescues (13 pairs)
    singles, pairs = f11_candidates(order, anchors)
    r1 = np.arange(n)
    allowed = np.ones((n, 256), dtype=bool)
    np.put_along_axis(allowed, order, False, axis=1)

    p_f11_rescue = np.zeros((n, 256), dtype=np.float32)
    for b_idx, bm in enumerate(singles):
        ok = allowed[r1, bm]
        val = np.clip(pr[:, b_idx], 0.0, 0.98)
        p_f11_rescue[r1[ok], bm[ok]] = np.maximum(p_f11_rescue[r1[ok], bm[ok]], val[ok])

    for p_idx, (b1, b2) in enumerate(pairs):
        val = np.clip(0.65 * pr[:, 32 + p_idx], 0.0, 0.95)
        ok1 = allowed[r1, b1]
        ok2 = allowed[r1, b2]
        p_f11_rescue[r1[ok1], b1[ok1]] = np.maximum(p_f11_rescue[r1[ok1], b1[ok1]], val[ok1])
        p_f11_rescue[r1[ok2], b2[ok2]] = np.maximum(p_f11_rescue[r1[ok2], b2[ok2]], val[ok2])

    probs = np.maximum(probs, p_f11_rescue)
    return probs.astype(np.float32)


@torch.no_grad()
def decode_hybrid(f11_comp: dict, f11_anc: list[int], f12_pred: dict, order: np.ndarray, base: np.ndarray,
                  mode: str, w_neural: float, device: torch.device) -> np.ndarray:
    n = len(base)
    pi_n = f12_pred["pi"] if isinstance(f12_pred["pi"], torch.Tensor) else torch.from_numpy(f12_pred["pi"])
    P_n = f12_pred["P"] if isinstance(f12_pred["P"], torch.Tensor) else torch.from_numpy(f12_pred["P"])
    gh_n = f12_pred["gap_hat"] if isinstance(f12_pred["gap_hat"], torch.Tensor) else torch.from_numpy(f12_pred["gap_hat"])
    p_marg = torch.einsum("bm,bmc->bc", pi_n.float(), P_n.float()).numpy()

    if mode == "submod_blend":
        p_tree = torch.from_numpy(f11_to_256_beam_probs(f11_comp, p_marg, order, base, f11_anc))
        # Append tree mode as M+1 mode with mixture weight (1 - w_neural)
        pi_blend = torch.cat([w_neural * pi_n.float(), torch.full((n, 1), 1.0 - w_neural)], dim=1)
        P_blend = torch.cat([P_n.float(), p_tree.unsqueeze(1)], dim=1)

        out = np.empty((n, 5), dtype="uint8")
        for start in range(0, n, 1024):
            end = min(n, start + 1024)
            S = submodular_greedy_swap(
                pi_blend[start:end].to(device),
                P_blend[start:end].to(device),
                gh_n[start:end].float().to(device),
                beta=0.05,
                swap_passes=3,
            )
            out[start:end] = S.cpu().numpy().astype("uint8")
        return out

    # shift9_anchored_blend: evaluate F11 candidate sets + F12 unconstrained top-5 using blended utility
    opts = f11_build_action_sets(order, base, f11_anc)  # (N, 173, 5)
    f11_scores = score_action_matrix(f11_comp, "blend", order, base, f11_anc, lam=1.5)  # (N, 173)
    valid = (opts != base[:, None, :]).any(2)
    f11_scores = np.where(valid, f11_scores, -1e6)

    # Also decode unconstrained neural 5-beam set and append as candidate #174 (base as #175)
    S_f12 = np.empty((n, 5), dtype="uint8")
    u_base_all = np.empty(n, dtype=np.float32)
    u_opts_all = np.empty((n, opts.shape[1] + 2), dtype=np.float32)

    all_sets = np.empty((n, opts.shape[1] + 2, 5), dtype="uint8")
    all_sets[:, :opts.shape[1]] = opts
    all_sets[:, -1] = base

    base_t = torch.from_numpy(base.astype(np.int64))
    for start in range(0, n, 512):
        end = min(n, start + 512)
        pi_b = pi_n[start:end].float().to(device)
        P_b = P_n[start:end].float().to(device)
        g_b = gh_n[start:end].float().to(device)
        s_top = submodular_greedy_swap(pi_b, P_b, g_b, beta=0.05, swap_passes=3)
        all_sets[start:end, -2] = s_top.cpu().numpy().astype("uint8")

        u_base = eval_set_utility(pi_b, P_b, g_b, base_t[start:end].to(device), beta=0.05)
        u_base_all[start:end] = u_base.cpu().numpy()

        # Evaluate all_sets utility vectorized over candidates
        cand_b = torch.from_numpy(all_sets[start:end].astype(np.int64)).to(device)  # (B, K_cands, 5)
        B_s, Kc, _ = cand_b.shape
        # P_b: (B, M, 256) -> gather across flattened Kc*5
        P_flat = torch.gather(P_b, 2, cand_b.view(B_s, Kc * 5).unsqueeze(1).expand(B_s, P_b.shape[1], Kc * 5))
        miss = torch.prod(1.0 - P_flat.view(B_s, P_b.shape[1], Kc, 5), dim=-1)  # (B, M, Kc)
        hit = 1.0 - torch.einsum("bm,bmk->bk", pi_b, miss)
        g_flat = torch.gather(g_b, 1, cand_b.view(B_s, Kc * 5)).view(B_s, Kc, 5).min(dim=-1).values
        u_opts_all[start:end] = (hit - 0.05 * g_flat).cpu().numpy() - u_base_all[start:end, None]

    # Combine normalized delta utilities
    f11_full = np.full((n, opts.shape[1] + 2), -1e6, dtype=np.float32)
    f11_full[:, :opts.shape[1]] = f11_scores
    f11_full[:, -2] = -0.05  # mild penalty for unanchored full swap unless F12 strongly prefers it
    f11_full[:, -1] = 0.0    # GPS base reference delta = 0

    blended = w_neural * u_opts_all + (1.0 - w_neural) * f11_full
    # Keep GPS base as slot -1 with score >= 0.005 threshold requirement for leaving base
    best_idx = blended[:, :-1].argmax(1)
    best_val = blended[np.arange(n), best_idx]
    chosen = np.where((best_val > 0.005)[:, None], all_sets[np.arange(n), best_idx], base)
    return chosen.astype("uint8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v3_f13_hybrid")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = build_crossfit_cache()
    val_bundle = load_val_bundle(verify_stage44=True)
    f11_comps = joblib.load(F11_OUT / "f11_cached_comps.joblib")
    f12_inner = joblib.load(F12_OUT / "f12_inner_preds.joblib")
    src_hashes = {
        **study_sources(),
        "protocol_v3": c.digest(PROTOCOL_V3),
        "f11_freeze": c.digest(F11_OUT / "freeze.json"),
        "f12_freeze": c.digest(F12_OUT / "freeze.json"),
        "f13_script": c.digest(Path(__file__).resolve()),
    }

    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}

    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        f12_fold_meta = json.loads((F12_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
        f11_fold_meta = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
        f12_kind = f12_fold_meta["config"]["kind"]

        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            f11_pack = f11_comps["inner"][pair][held]
            f12_pred = f12_inner[pair][f12_kind][held]
            for cname, mode, w_n in CONFIGS:
                pred_c = decode_hybrid(f11_pack["comp"], f11_pack["anc"], f12_pred, ev["order"], ev["base"], mode, w_n, device)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))

        rep_name, inner_tbl = select_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        _, rep_mode, rep_w = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)

        vc = val_bundle[s]
        ix = vc["ix"]
        f11_anc = f11_fold_meta["anchors"]
        for sd in SEEDS:
            f11_comp_val = f11_comps["val"][s][sd]
            with np.load(F12_OUT / f"probs{s}_seed{sd}.npz") as npz:
                f12_pred_val = dict(pi=npz["pi"], P=npz["P"], gap_hat=npz["gap_hat"])
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_hybrid(f11_comp_val, f11_anc, f12_pred_val, vc["order"][ix], vc["gps_base"][ix], rep_mode, rep_w, device)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)

        meta = dict(
            train=ids,
            representative=rep_name,
            config=dict(mode=rep_mode, w_neural=rep_w, f12_kind=f12_kind),
            inner_table=inner_tbl,
            f11_fold_sha256=c.digest(F11_OUT / f"fold{s}.json"),
            f12_fold_sha256=c.digest(F12_OUT / f"fold{s}.json"),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F13 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ref_picks = load_primary_ref_picks()["primary"]
    ev = evaluate_multiseed_picks(picks_by_seed, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label="f13_gpu_hybrid_ensemble")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    passed, reasons = passes_operational_rule(agg)
    agg["op_pass"] = bool(passed)
    agg["op_reasons"] = "; ".join(reasons) if reasons else "PASS"
    pd.DataFrame([agg]).to_csv(OUT / "summary.csv", index=False)
    ev["seed_df"].to_csv(OUT / "seeds.csv", index=False)
    ev["blocks"].to_csv(OUT / "blocks.csv", index=False)

    print(
        f"\n[f13_gpu_hybrid_ensemble] macro={agg['macro']:.5f}% (std={agg['macro_std']:.4f}) | "
        f"vs GPS={agg['delta_gps_pp']:+.4f} pp | vs Ref={agg['delta_ref_pp']:+.4f} pp | "
        f"LOSO_min={agg['loso_ref_min']:+.4f} pp | loss={agg['loss_db']:.4f} dB | "
        f"op={'PASS' if passed else 'MISS'} ({agg['op_reasons']}) | {agg['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
