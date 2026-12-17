"""Budget-matched companion benchmark on the 96-drive 3GPP TR 37.885 confirmation cohort."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.imm_bayes_v9 import submodular_greedy_select
from src.replay_v8 import local, merge
from src.sim_3gpp_v2v_v9 import (
    _BEAM_ABS_AZ,
    LAGS,
    _circular_diffuse,
    _run_bayes_tracker_grid,
    _simulate_batch,
    build_ula_kernel,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3_v9"
CONDITIONS = [(sp, pb) for pb in (0.0, 0.25) for sp in (0.25, 0.75, 1.5, 2.5)]
CONFIRM_SEEDS = (20271201, 20271202, 20271203)
K_BUDGETS = (5, 6, 7)


def _eval_fixed_k_variants(bt, k3, m_util, tuned_cfg, k_budget=5, use_gpu=True):
    """Run identical 3GPP analytical tracker & fixed_hybrid equations at probe budget k_budget."""
    n_drives, n_frames, _ = bt["p_all"].shape
    p_all = bt["p_all"]
    half_k = k_budget // 2
    init_k = np.arange(32 - half_k, 32 - half_k + k_budget, dtype=int)

    cd_hld = np.abs((bt["rel_hold"][:, :, None] - _BEAM_ABS_AZ[None, None, :] + np.pi) % (2.0 * np.pi) - np.pi)
    c_hold = cd_hld.argmin(2)

    cd_imm = np.abs((bt["rel_imm"][:, :, None] - _BEAM_ABS_AZ[None, None, :] + np.pi) % (2.0 * np.pi) - np.pi)
    beam_idx_dist = cd_imm * (256.0 / (2.0 * np.pi))

    def _prior(sigma_p_mult, sig_p_arr):
        sigma_th = 1.0 / np.sqrt(np.maximum(bt["kap_del"], 0.25)) + (sigma_p_mult * sig_p_arr) / np.maximum(bt["rng_del"], 3.0)
        sigma_b = np.sqrt(4.5 ** 2 + (0.65 * (256.0 / (2.0 * np.pi)) * sigma_th) ** 2)
        lw = -0.5 * (beam_idx_dist / sigma_b[:, :, None]) ** 2
        lw -= lw.max(2, keepdims=True)
        b_p = np.exp(lw)
        b_p = b_p / b_p.sum(2, keepdims=True) + (1e-5 / 256.0)
        b_p /= b_p.sum(2, keepdims=True)
        return b_p, sigma_b

    k3_frz, _, m_frz = build_ula_kernel(w_u=0.50)
    b_frz, sb_frz = _prior(np.sqrt(2.0), np.full_like(bt["sig_p_del"], 0.35))
    b_tun, sb_tun = _prior(tuned_cfg["sigma_p_mult"], bt["sig_p_del"])

    idx_grid = np.arange(256)[None, :, None]
    beam_per_rad = 256.0 / (2.0 * np.pi)
    pm_del = 1.0 / (1.0 + np.exp(-np.clip((bt["spd_del"] - 1.0) / 0.5, -20.0, 20.0)))
    spd_del, rng_del, omg_del = bt["spd_del"], bt["rng_del"], bt["omg_del"]

    sigma_rf0_tun = 1.2 if tuned_cfg["c_lag_sim"] == 0.5 else 2.0
    sigma_g_tun = 6.0 if tuned_cfg["sigma_lik_sim"] == 2.0 else 10.0

    def _run_tracker(b_imm, sigma_beam, util_m, c_lag_v, s_rf0, s_lik, s_g, lag):
        bay = np.tile(init_k, (n_drives, n_frames, 1))
        belief = np.full((n_drives, n_frames, 256), 1.0 / 256.0, dtype=np.float64)
        dt_lag = lag * 0.1
        for t in range(lag, n_frames):
            prev_b = bay[:, t - lag]
            obs_m = np.take_along_axis(p_all[:, t - lag], prev_b, axis=1)
            obs_max = obs_m.max(1, keepdims=True)
            w_obs = np.exp(np.clip((obs_m - obs_max) / 2.0, -30.0, 0.0))
            w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
            margin = obs_max[:, 0] - np.median(obs_m, axis=1)

            t_idx = min(t, 199)
            ang_floor = 0.0009 + 0.0391 * pm_del[:, t_idx]
            ang_rate = np.sqrt((spd_del[:, t_idx] / np.maximum(rng_del[:, t_idx], 5.0)) ** 2 + omg_del[:, t_idx] ** 2 + ang_floor)
            sigma_diff = np.sqrt(s_rf0 ** 2 + c_lag_v * (dt_lag * beam_per_rad * ang_rate) ** 2)
            b_pred = _circular_diffuse(belief[:, t - lag], sigma_diff)

            cd = np.abs(idx_grid - prev_b[:, None, :])
            cd = np.minimum(cd, 256 - cd)
            eps_rf = np.where(margin < 1.0, 0.15, 0.02)[:, None]
            lik = eps_rf + (np.exp(-0.5 * (cd / s_lik) ** 2) * w_obs[:, None, :]).sum(2)
            b_rf = b_pred * lik
            b_rf /= np.maximum(b_rf.sum(1, keepdims=True), 1e-12)

            if t_idx >= 27:
                d_innov = np.abs(b_rf.argmax(1) - b_imm[:, t_idx].argmax(1))
                d_innov = np.minimum(d_innov, 256 - d_innov)
                clear_rf = (margin > 2.5) & (sigma_diff < 10.0)
                gate = np.where(clear_rf, np.exp(-0.5 * (d_innov / s_g) ** 2), 1.0)
                prec_rf = np.where(margin < 1.0, 0.35, 1.0) / (sigma_diff ** 2 + 4.0)
                prec_gps = gate / (sigma_beam[:, t_idx] ** 2 + 4.0)
                w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
                b_fused = (1.0 - w_gps) * b_rf + w_gps * b_imm[:, t_idx]
                b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
            else:
                b_fused = b_rf
            belief[:, t] = b_fused
            bay[:, t] = submodular_greedy_select(b_fused, util_m, k=k_budget, use_gpu=use_gpu)
        return bay

    out = {}
    for lag in LAGS:
        hyb = np.tile(init_k, (n_drives, n_frames, 1))
        k_rf = (k_budget + 1) // 2
        for t in range(lag, n_frames):
            obs_h = np.take_along_axis(p_all[:, t - lag], hyb[:, t - lag], axis=1)
            w_h = hyb[np.arange(n_drives), t - lag, obs_h.argmax(1)]
            hyb[:, t] = merge(local(w_h, k_rf), local(c_hold[:, min(t, 199)], k_budget), k_budget)
        out[f"fixed_hybrid_k{k_budget}_L{lag}"] = hyb[:, 27:]
        out[f"imm_bayes_frozen_k{k_budget}_L{lag}"] = _run_tracker(b_frz, sb_frz, m_frz, 1.5, 2.0, 3.0, 10.0, lag)[:, 27:]
        out[f"imm_bayes_k{k_budget}_L{lag}"] = _run_tracker(
            b_tun, sb_tun, m_util, tuned_cfg["c_lag_sim"], sigma_rf0_tun, tuned_cfg["sigma_lik_sim"], sigma_g_tun, lag
        )[:, 27:]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tuned_cfg = json.loads((OUT / "sim_3gpp_choice.json").read_text())["selected_cfg"]
    k3_tun, _, m_tun = build_ula_kernel(w_u=tuned_cfg["w_u_sim"])

    rows = []
    for sp, pb in CONDITIONS:
        seed_bts = [_simulate_batch(sp, pb, n_drives=32, seed=seed) for seed in CONFIRM_SEEDS]
        bt = {
            k: (
                np.concatenate([b_s[k] for b_s in seed_bts], axis=0)
                if isinstance(seed_bts[0][k], np.ndarray) and seed_bts[0][k].ndim > 0
                else seed_bts[0][k]
            )
            for k in seed_bts[0]
        }
        p_eval = bt["p_all"][:, 27:]
        best_eval = p_eval.max(2)
        noise_dbm = -88.0

        _, _, crc_map = _run_bayes_tracker_grid(
            96,
            200,
            bt["p_all"],
            bt["spd_del"],
            bt["rng_del"],
            bt["omg_del"],
            bt["rel_imm"],
            bt["kap_del"],
            bt["sig_p_del"],
            k3_tun,
            m_tun,
            sigma_p_mult=tuned_cfg["sigma_p_mult"],
            sigma_rf0=1.2 if tuned_cfg["c_lag_sim"] == 0.5 else 2.0,
            c_lag_sim=tuned_cfg["c_lag_sim"],
            sigma_lik_sim=tuned_cfg["sigma_lik_sim"],
            sigma_g_sim=6.0 if tuned_cfg["sigma_lik_sim"] == 2.0 else 10.0,
            run_crc=True,
            use_gpu=True,
        )
        for lag in LAGS:
            k_m, gap_m, snr_m, out_m = crc_map[lag]
            rows.append(
                dict(
                    sigma_p=float(sp),
                    p_blk=float(pb),
                    lag=int(lag),
                    k_budget=-1,
                    method=f"imm_crc{lag}",
                    mean_k=float(k_m.mean()),
                    cov_pct=float(100.0 * (gap_m <= 3.0).mean()),
                    loss_db=float(gap_m.mean()),
                    severe_pct=float(100.0 * (gap_m > 10.0).mean()),
                    outage_pct=float(100.0 * out_m.mean()),
                )
            )

        for k_val in K_BUDGETS:
            preds_k = _eval_fixed_k_variants(bt, k3_tun, m_tun, tuned_cfg, k_budget=k_val, use_gpu=True)
            for mname, picks in preds_k.items():
                lag_m = int(mname.rsplit("_L", 1)[1])
                base_name = mname.rsplit("_L", 1)[0]
                p_sel = np.take_along_axis(p_eval, picks, axis=2).max(2)
                gap = best_eval - p_sel
                rows.append(
                    dict(
                        sigma_p=float(sp),
                        p_blk=float(pb),
                        lag=lag_m,
                        k_budget=int(k_val),
                        method=base_name,
                        mean_k=float(k_val),
                        cov_pct=float(100.0 * (gap <= 3.0).mean()),
                        loss_db=float(gap.mean()),
                        severe_pct=float(100.0 * (gap > 10.0).mean()),
                        outage_pct=float(100.0 * ((p_sel - noise_dbm) < 0.0).mean()),
                    )
                )
        print(f"Budget-matched sigma_p={sp}, p_blk={pb} (96 drives GPU) complete.", flush=True)

    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["sigma_p", "p_blk", "lag", "method"], as_index=False)[
            ["k_budget", "mean_k", "cov_pct", "loss_db", "severe_pct", "outage_pct"]
        ]
        .mean()
    )
    overall = (
        agg.groupby(["lag", "method"], as_index=False)[
            ["k_budget", "mean_k", "cov_pct", "loss_db", "severe_pct", "outage_pct"]
        ]
        .mean()
        .sort_values(["lag", "mean_k", "cov_pct"], ascending=[True, True, False])
    )
    agg.to_csv(OUT / "sim_3gpp_budget_matched_cond.csv", index=False)
    overall.to_csv(OUT / "sim_3gpp_budget_matched.csv", index=False)
    print("\n=== Budget-Matched 96-Drive 3GPP Companion Summary ===")
    print(overall.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
