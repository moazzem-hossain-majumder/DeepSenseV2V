"""32-Drive Curved-Corridor Multi-Perturbation Hardware & Blockage Stress Suite.

Evaluates open-loop geometry, legacy 4-fold open-loop F14, Fixed Hybrid, zero-tuning
AC-GPS, zero-tuning AC-Bayes (with Proposition 3 contaminated-prior Bayes gate), and
closed-loop Online CRC across 32 trajectories and 6 perturbations read-only from
data/processed/dhaka_v2/: reference, gps2m, blockage (25 dB), yaw (7 deg), reversed
(flipped within-panel codebook), and combined. Writes results/phase3_v9/stress_dhaka_summary.csv.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.dhaka_channel import CASES, ROOT, ROUTES, TARGET, track
from src.imm_bayes_v9 import _circular_diffuse, submodular_greedy_select
from src.replay_v8 import local, merge
from src.sim_3gpp_v2v_v9 import (
    _BEAM_ABS_AZ,
    _az_to_spread5,
    _cartesian_imm_heading,
    build_ula_kernel,
)

OUT = ROOT / "results" / "phase3_v9"
LAGS = (1, 5, 24)


def _prepare_case_features(tracks, sigma_p):
    """Build causal 5-row (0.5 s) delayed GNSS coordinates and AC kinematic states."""
    n_d = len(tracks)
    n_f = len(tracks[0]["rx"])
    gps_rx = np.stack([tr["rx"] + sigma_p * tr["noise"][:, 0] for tr in tracks], axis=0)
    gps_tx = np.stack([tr["tx"] + sigma_p * tr["noise"][:, 1] for tr in tracks], axis=0)

    d2_rx = gps_rx[:, 2:] - 2.0 * gps_rx[:, 1:-1] + gps_rx[:, :-2]
    d2_sq = np.pad((d2_rx ** 2).sum(axis=2), ((0, 0), (2, 0)), mode="edge")
    ema_sq = np.zeros_like(d2_sq)
    ema_sq[:, 0] = d2_sq[:, 0]
    for t in range(1, n_f):
        ema_sq[:, t] = 0.90 * ema_sq[:, t - 1] + 0.10 * d2_sq[:, t]
    sig_p_hat = np.clip(np.sqrt(ema_sq / 0.84), 0.2, 3.5)

    # Baseline raw + hold 3 m heading
    v_rx_raw = (gps_rx[:, 2:] - gps_rx[:, :-2]) / 0.2
    v_rx = np.pad(v_rx_raw, ((0, 0), (2, 0), (0, 0)), mode="edge")
    v_rx_1s = np.pad((gps_rx[:, 10:] - gps_rx[:, :-10]) / 1.0, ((0, 0), (10, 0), (0, 0)), mode="edge")
    v_tx_1s = np.pad((gps_tx[:, 10:] - gps_tx[:, :-10]) / 1.0, ((0, 0), (10, 0), (0, 0)), mode="edge")
    seg_spd = np.linalg.norm(v_rx, axis=2)
    hdg_raw = np.arctan2(v_rx[:, :, 1], v_rx[:, :, 0])
    m_spd = np.zeros((n_d, n_f))
    for t in range(16, n_f):
        m_spd[:, t] = seg_spd[:, t - 14 : t + 1 : 2].mean(1)
    hdg_hold = hdg_raw.copy()
    for i in range(n_d):
        anc = gps_rx[i, 0].copy()
        last = None
        for t in range(n_f):
            da = gps_rx[i, t] - anc
            if np.linalg.norm(da) >= 3.0:
                last = np.arctan2(da[1], da[0])
                anc = gps_rx[i, t].copy()
            if m_spd[i, t] < 3.0 and last is not None:
                hdg_hold[i, t] = last

    v_rx_base = v_rx_1s * np.clip((m_spd - 1.0) / 2.0, 0.0, 1.0)[:, :, None]
    v_tx_base = v_tx_1s * np.clip((np.linalg.norm(v_tx_1s, axis=2) - 1.5) / 2.0, 0.0, 1.0)[:, :, None]
    delta_base = (gps_tx + 0.5 * v_tx_base) - (gps_rx + 0.5 * v_rx_base)
    bear_base = np.arctan2(delta_base[:, :, 1], delta_base[:, :, 0])

    # Noise-envelope AC kinematics
    hdg_imm = np.zeros_like(hdg_raw)
    kap_imm = np.zeros_like(hdg_raw)
    spd_imm = np.zeros_like(hdg_raw)
    omg_imm = np.zeros_like(hdg_raw)
    for i in range(n_d):
        hdg_imm[i], kap_imm[i], spd_imm[i], omg_imm[i] = _cartesian_imm_heading(
            gps_rx[i], sig_p_arr=sig_p_hat[i]
        )

    spd_tx_clean = np.maximum(np.linalg.norm(v_tx_1s, axis=2) - 2.0 * sig_p_hat, 0.0)
    v_rx_eff = v_rx_1s * np.clip((spd_imm - 1.0) / 2.0, 0.0, 1.0)[:, :, None]
    v_tx_eff = v_tx_1s * np.clip((spd_tx_clean - 1.0) / 2.0, 0.0, 1.0)[:, :, None]
    raw_delta = (gps_tx + 0.5 * v_tx_eff) - (gps_rx + 0.5 * v_rx_eff)
    rel_spd = np.linalg.norm(v_tx_eff - v_rx_eff, axis=2)

    sm_delta = np.zeros_like(raw_delta)
    sm_delta[:, 0] = raw_delta[:, 0]
    for t in range(1, n_f):
        pm_rel = 1.0 / (
            1.0 + np.exp(-np.clip((np.maximum(spd_imm[:, t], spd_tx_clean[:, t]) - 1.5) / 0.5, -20.0, 20.0))
        )
        alpha_d = (0.08 * (1.0 - pm_rel) + 0.85 * pm_rel)[:, None]
        sm_delta[:, t] = (1.0 - alpha_d) * sm_delta[:, t - 1] + alpha_d * raw_delta[:, t]
    bear_imm = np.arctan2(sm_delta[:, :, 1], sm_delta[:, :, 0])
    rng_gps = np.maximum(np.linalg.norm(sm_delta, axis=2), 3.0)

    # Shift GNSS inputs strictly back by 5 rows (0.5 s) matching TARGET = END + 5
    rel_hold = np.zeros((n_d, n_f))
    rel_hold[:, 5:] = (bear_base[:, :-5] - hdg_hold[:, :-5] + np.pi) % (2.0 * np.pi) - np.pi
    rel_imm = np.zeros((n_d, n_f))
    rel_imm[:, 5:] = (bear_imm[:, :-5] - hdg_imm[:, :-5] + np.pi) % (2.0 * np.pi) - np.pi

    return dict(
        rel_hold=rel_hold,
        rel_imm=rel_imm,
        kap_del=np.pad(kap_imm[:, :-5], ((0, 0), (5, 0)), mode="edge"),
        spd_del=np.pad(rel_spd[:, :-5], ((0, 0), (5, 0)), mode="edge"),
        rng_del=np.pad(rng_gps[:, :-5], ((0, 0), (5, 0)), mode="edge"),
        omg_del=np.pad(omg_imm[:, :-5], ((0, 0), (5, 0)), mode="edge"),
        sig_del=np.pad(sig_p_hat[:, :-5], ((0, 0), (5, 0)), mode="edge"),
    )


def _eval_stress_case(case_name, p_all, feat, geom_picks, f14_folds, k3_ula, m_util, use_gpu=True):
    """Evaluate all methods on one perturbation case with zero per-case retuning."""
    n_d, n_f, _ = p_all.shape
    t_eval = TARGET  # 21..199 (179 frames/drive)
    beam_per_rad = 256.0 / (2.0 * np.pi)
    idx_grid = np.arange(256)[None, :, None]

    # Build causal AC-GPS prior using frozen DeepSense parameters (sigma_p_mult=1.414, c_lag=1.5, sigma_lik=3.0)
    cd_imm = np.abs((feat["rel_imm"][:, :, None] - _BEAM_ABS_AZ[None, None, :] + np.pi) % (2.0 * np.pi) - np.pi)
    sigma_theta = 1.0 / np.sqrt(np.maximum(feat["kap_del"], 0.25)) + (1.414 * feat["sig_del"]) / np.maximum(
        feat["rng_del"], 3.0
    )
    sigma_beam = np.sqrt(4.5 ** 2 + (0.65 * beam_per_rad * sigma_theta) ** 2)
    lw = -0.5 * ((cd_imm * beam_per_rad) / sigma_beam[:, :, None]) ** 2
    lw -= lw.max(2, keepdims=True)
    b_imm = np.exp(lw)
    b_imm = b_imm / b_imm.sum(2, keepdims=True) + (1e-5 / 256.0)
    b_imm /= b_imm.sum(2, keepdims=True)

    hold_picks = np.stack([_az_to_spread5(feat["rel_hold"][:, t]) for t in range(n_f)], axis=1)
    ac_gps_picks = submodular_greedy_select(b_imm.reshape(-1, 256), m_util, k=5, use_gpu=use_gpu).reshape(n_d, n_f, 5)
    pm_del = 1.0 / (1.0 + np.exp(-np.clip((feat["spd_del"] - 1.0) / 0.5, -20.0, 20.0)))

    init5 = np.array([30, 31, 32, 33, 34])
    results = {}
    results["geometry_cv"] = (geom_picks, None)
    results["f14_open"] = (f14_folds, None)
    results["ac_gps"] = (ac_gps_picks[:, t_eval], None)

    t0 = int(t_eval[0])
    noise_dbm = -72.0
    alpha_crc, gamma_crc = 0.05, 0.05

    for lag in LAGS:
        hyb = np.tile(init5, (n_d, n_f, 1))
        bay = np.tile(init5, (n_d, n_f, 1))
        bel = np.full((n_d, n_f, 256), 1.0 / 256.0, dtype=np.float64)
        dt_lag = lag * 0.1

        crc_picks = np.full((n_d, n_f, 8), -1, dtype=int)
        crc_picks[:, :, :5] = init5
        crc_bel = np.full((n_d, n_f, 256), 1.0 / 256.0, dtype=np.float64)
        tau = np.full(n_d, alpha_crc, dtype=np.float64)
        crc_out_hist = np.zeros((n_d, n_f), dtype=np.float64)
        crc_k_mat = np.full((n_d, n_f), 5, dtype=int)
        crc_gap_mat = np.zeros((n_d, n_f), dtype=np.float64)

        def _step_bayes(bel_prev, prev_b, obs_vals, valid_mask, t_idx):
            obs_m = np.where(valid_mask, obs_vals, -1e9)
            omax = obs_m.max(1, keepdims=True)
            w_obs = np.where(valid_mask, np.exp(np.clip((obs_m - omax) / 2.0, -30.0, 0.0)), 0.0)
            w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
            obs_med = np.array([np.median(obs_vals[i, valid_mask[i]]) for i in range(n_d)])
            marg = omax[:, 0] - obs_med

            ang_floor = 0.0009 + 0.0391 * pm_del[:, t_idx]
            ang_rate = np.sqrt(
                (feat["spd_del"][:, t_idx] / np.maximum(feat["rng_del"][:, t_idx], 5.0)) ** 2
                + feat["omg_del"][:, t_idx] ** 2
                + ang_floor
            )
            sig_diff = np.sqrt(2.0 ** 2 + 1.5 * (dt_lag * beam_per_rad * ang_rate) ** 2)
            b_pred = _circular_diffuse(bel_prev, sig_diff)
            cd = np.minimum(np.abs(idx_grid - np.maximum(prev_b, 0)[:, None, :]), 256 - np.abs(idx_grid - np.maximum(prev_b, 0)[:, None, :]))
            eps_rf = np.where(marg < 1.0, 0.15, 0.02)[:, None]
            lik = eps_rf + (np.exp(-0.5 * (cd / 3.0) ** 2) * w_obs[:, None, :]).sum(2)
            b_rf = b_pred * lik
            b_rf /= np.maximum(b_rf.sum(1, keepdims=True), 1e-12)

            if t_idx >= t0:
                # Proposition 3 exact contaminated-prior LoS responsibility pi_t (eps0 = 0.15)
                overlap = (b_rf * b_imm[:, t_idx]).sum(1)
                pi_t = (0.85 * overlap) / np.maximum(0.85 * overlap + 0.15 / 256.0, 1e-18)
                clear_rf = (marg > 2.5) & (sig_diff < 10.0)
                gate = np.where(clear_rf, pi_t, 1.0)
                prec_rf = np.where(marg < 1.0, 0.35, 1.0) / (sig_diff ** 2 + 4.0)
                prec_gps = gate / (sigma_beam[:, t_idx] ** 2 + 4.0)
                w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
                b_fused = (1.0 - w_gps) * b_rf + w_gps * b_imm[:, t_idx]
                b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
                return b_fused
            return b_rf

        for t in range(lag, n_f):
            oh = np.take_along_axis(p_all[:, t - lag], hyb[:, t - lag], axis=1)
            wh = hyb[np.arange(n_d), t - lag, oh.argmax(1)]
            hyb[:, t] = merge(local(wh, 3), hold_picks[:, t], 5)

            prev_b = bay[:, t - lag]
            ob = np.take_along_axis(p_all[:, t - lag], prev_b, axis=1)
            bf = _step_bayes(bel[:, t - lag], prev_b, ob, np.ones_like(prev_b, dtype=bool), t)
            bel[:, t] = bf
            bay[:, t] = submodular_greedy_select(bf, m_util, k=5, use_gpu=use_gpu)

            if lag == 1:
                prev_c = crc_picks[:, t - lag]
                vc = prev_c >= 0
                oc = np.take_along_axis(p_all[:, t - lag], np.maximum(prev_c, 0), axis=1)
                bc = _step_bayes(crc_bel[:, t - lag], prev_c, oc, vc, t)
                crc_bel[:, t] = bc
                if t >= t0:
                    if (t - lag) >= t0:
                        tau = np.clip(tau + gamma_crc * (alpha_crc - crc_out_hist[:, t - lag]), 0.0, 1.0)
                    ordered = submodular_greedy_select(bc, k3_ula, k=8, use_gpu=use_gpu)
                    cur = np.zeros((n_d, 256), dtype=np.float64)
                    cum_risk = np.empty((n_d, 8), dtype=np.float64)
                    for m_i in range(8):
                        cur = np.maximum(cur, k3_ula[:, ordered[:, m_i]].T)
                        cum_risk[:, m_i] = 1.0 - (bc * cur).sum(1)
                    crc_picks[:, t, :] = -1
                    for d_i in range(n_d):
                        qual = np.flatnonzero(cum_risk[d_i] <= tau[d_i])
                        kt = int(qual[0] + 1) if len(qual) else 8
                        chosen = ordered[d_i, :kt]
                        crc_picks[d_i, t, :kt] = chosen
                        crc_k_mat[d_i, t] = kt
                        sel_p = float(p_all[d_i, t, chosen].max())
                        crc_gap_mat[d_i, t] = float(p_all[d_i, t].max() - sel_p)
                        crc_out_hist[d_i, t] = 1.0 if (sel_p - noise_dbm) < 0.0 else 0.0
                else:
                    crc_picks[:, t, :5] = submodular_greedy_select(bc, m_util, k=5, use_gpu=use_gpu)

        results[f"fixed_hybrid{lag}"] = (hyb[:, t_eval], None)
        results[f"ac_bayes{lag}"] = (bay[:, t_eval], None)
        if lag == 1:
            results["ac_crc1"] = (None, (crc_gap_mat[:, t_eval], crc_k_mat[:, t_eval], crc_out_hist[:, t_eval]))

    p_eval = p_all[:, t_eval]
    best_eval = p_eval.max(2)
    gaps_by_method = {}
    extra_by_method = {}
    for meth, (picks_arr, crc_tuple) in results.items():
        if meth == "f14_open":
            # Evaluate across all 4 folds x 3 seeds, averaging per track matching dhaka_score.py
            g_list = []
            for fold_arr in picks_arr:
                sel_p = np.take_along_axis(p_eval, fold_arr, axis=2).max(2)
                g_list.append(best_eval - sel_p)
            gaps_by_method[meth] = np.stack(g_list, axis=0)  # (K_folds, 32, 179)
            extra_by_method[meth] = (5.0, np.nan)
        elif crc_tuple is not None:
            gap_c, k_c, out_c = crc_tuple
            gaps_by_method[meth] = gap_c[None, :, :]
            extra_by_method[meth] = (float(k_c.mean()), float(100.0 * out_c.mean()))
        else:
            sel_p = np.take_along_axis(p_eval, picks_arr, axis=2).max(2)
            gaps_by_method[meth] = (best_eval - sel_p)[None, :, :]
            extra_by_method[meth] = (5.0, np.nan)

    # Route-stratified 4,000-draw paired bootstrap matching src/dhaka_score.py
    rng = np.random.default_rng(218)
    draws = (rng.integers(0, 8, (4000, 4, 8)) + 8 * np.arange(4)[None, :, None]).reshape(4000, 32)
    cov_b1_trk = (100.0 * (gaps_by_method["ac_bayes1"][0] <= 3.0)).mean(1)
    cov_h1_trk = (100.0 * (gaps_by_method["fixed_hybrid1"][0] <= 3.0)).mean(1)
    cov_f14_trk = np.mean([100.0 * (g <= 3.0) for g in gaps_by_method["f14_open"]], axis=0).mean(1)
    d_hyb = cov_b1_trk - cov_h1_trk
    d_f14 = cov_b1_trk - cov_f14_trk
    lo_h, hi_h = np.percentile(d_hyb[draws].mean(1), [2.5, 97.5])
    lo_f, hi_f = np.percentile(d_f14[draws].mean(1), [2.5, 97.5])

    out_rows = []
    for meth, g_stack in gaps_by_method.items():
        cov_trk = np.mean([100.0 * (g <= 3.0) for g in g_stack], axis=0).mean(1)
        loss_trk = g_stack.mean(axis=(0, 2))
        sev_trk = np.mean([100.0 * (g > 10.0) for g in g_stack], axis=0).mean(1)
        mean_k, out_pct = extra_by_method[meth]
        out_rows.append(
            dict(
                case=case_name,
                method=meth,
                mean_k=mean_k,
                cov_pct=float(cov_trk.mean()),
                loss_db=float(loss_trk.mean()),
                severe_pct=float(sev_trk.mean()),
                crc_outage_pct=out_pct,
                delta_vs_hyb1_cov=float(d_hyb.mean()) if meth == "ac_bayes1" else np.nan,
                ci_lo_hyb1=float(lo_h) if meth == "ac_bayes1" else np.nan,
                ci_hi_hyb1=float(hi_h) if meth == "ac_bayes1" else np.nan,
                delta_vs_f14_cov=float(d_f14.mean()) if meth == "ac_bayes1" else np.nan,
                ci_lo_f14=float(lo_f) if meth == "ac_bayes1" else np.nan,
                ci_hi_f14=float(hi_f) if meth == "ac_bayes1" else np.nan,
            )
        )
    return out_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tracks = [track(r, j) for r in ROUTES for j in range(8)]
    k3_ula, _, m_util = build_ula_kernel(w_u=0.50)

    receipt = json.loads((ROOT / "results/dhaka_v2/receipt.json").read_text())
    sigmas_meta = receipt["sigmas"]

    with np.load(ROOT / "data/processed/dhaka_v2/inputs.npz") as f:
        geom_all = f["geometry"].reshape(len(sigmas_meta), 32, len(TARGET), 5).astype(int)

    fold_data = {}
    for s in (36, 37, 38, 39):
        with np.load(ROOT / f"data/processed/dhaka_v2/fold{s}.npz") as f:
            fold_data[s] = f["f14"].reshape(3, len(sigmas_meta), 32, len(TARGET), 5).astype(int)

    # Precompute causal features for sigma_p=0.25 and sigma_p=2.0
    feats_by_sig = {}
    case_list = ("reference", "gps2m", "blockage", "yaw", "reversed", "combined")
    all_rows = []
    for case in case_list:
        sig_p = float(CASES[case][0])
        if sig_p not in feats_by_sig:
            feats_by_sig[sig_p] = _prepare_case_features(tracks, sig_p)
        ix_sig = sigmas_meta.index(sig_p)
        geom_picks = geom_all[ix_sig]
        f14_list = [fold_data[s][sd, ix_sig] for s in (36, 37, 38, 39) for sd in range(3)]
        with np.load(ROOT / f"data/processed/dhaka_v2/{case}.npz") as f:
            p_all = f["power_dbm"]
        rows = _eval_stress_case(case, p_all, feats_by_sig[sig_p], geom_picks, f14_list, k3_ula, m_util)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "stress_dhaka_summary.csv", index=False)

    piv = df.pivot(index="case", columns="method", values="cov_pct").reindex(index=list(case_list))
    cols = ["geometry_cv", "f14_open", "ac_gps", "fixed_hybrid1", "ac_bayes1", "ac_crc1", "fixed_hybrid5", "ac_bayes5", "fixed_hybrid24", "ac_bayes24"]
    print("\n=== 32-Drive Curved-Corridor Perturbation Stress Suite (Coverage %) ===")
    print(piv[cols].round(2).to_string())
    print("\n=== AC-Bayes L1 Paired Contrasts vs Fixed Hybrid L1 & Open F14 ===")
    b1 = df[df["method"] == "ac_bayes1"][["case", "cov_pct", "loss_db", "delta_vs_hyb1_cov", "ci_lo_hyb1", "ci_hi_hyb1", "delta_vs_f14_cov", "ci_lo_f14", "ci_hi_f14"]]
    print(b1.round(2).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
