"""Phase 3A: Standardized 3GPP TR 37.885 60 GHz 4-Panel V2V Channel & Mobility Simulator.

Validates IMM-GPS, IMM-Bayes RF+GPS fusion, and Online CRC on 48 independent 200-frame
drives (24 Urban stop-and-go + intersection turns, 24 Highway overtaking), sweeping
correlated GNSS noise sigma_p in {0.25, 0.75, 1.5, 2.5} m and blockage p_blk in {0.0, 0.25}.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.imm_bayes_v9 import _circular_diffuse, submodular_greedy_select
from src.replay_v8 import local, merge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3_v9"
FC_GHZ = 62.64
LAGS = (1, 5, 24)

# Precompute 256-beam 4-panel ULA array response grid over azimuth [-pi, pi).
_PANELS = np.arange(4, dtype=np.float64)[:, None] * (np.pi / 2.0)
_STEER = np.linspace(-np.pi / 4.0, np.pi / 4.0, 64, dtype=np.float64)[None, :]
_BEAM_PANEL_AZ = np.repeat(_PANELS[:, 0], 64)
_BEAM_STEER = _STEER.repeat(4, axis=0).ravel()
_BEAM_ABS_AZ = (_BEAM_PANEL_AZ + _BEAM_STEER + np.pi) % (2.0 * np.pi) - np.pi


def path_loss_db(dist_m, env="urban", blocked=False, shadow_db=0.0):
    """3GPP TR 37.885 Table 6.2.1-1 path loss at f_c = 62.64 GHz (dB)."""
    d = np.maximum(np.asarray(dist_m, dtype=np.float64), 3.0)
    if env == "urban":
        pl = 38.77 + 16.7 * np.log10(d) + 18.2 * np.log10(FC_GHZ)
    elif env == "highway":
        pl = 32.4 + 20.0 * np.log10(d) + 20.0 * np.log10(FC_GHZ)
    else:
        raise ValueError(f"Unknown env: {env}")
    return pl + shadow_db + np.where(blocked, 20.0, 0.0)


def panel_array_gain_linear(rel_az_rad):
    """4-panel 16-element half-wavelength ULA + 3GPP element pattern power gain for rel_az_rad."""
    rel_az = np.asarray(rel_az_rad, dtype=np.float64)[..., None]  # (..., 1)
    # Local azimuth relative to each of the 4 panel normals (256 beams).
    alpha = (rel_az - _BEAM_PANEL_AZ + np.pi) % (2.0 * np.pi) - np.pi
    # 3GPP TR 38.901 directional element pattern (theta_3dB = 65 deg, A_m = 30 dB).
    elem_atten_db = np.minimum(12.0 * (alpha / np.deg2rad(65.0)) ** 2, 30.0)
    elem_gain = 10.0 ** (-elem_atten_db / 10.0)
    # 16-element ULA factor; clamp incident angle to front hemisphere of panel.
    n_ant = 16
    psi = np.pi * (np.sin(np.clip(alpha, -np.pi / 2.0, np.pi / 2.0)) - np.sin(_BEAM_STEER))
    num = np.sin(0.5 * n_ant * psi)
    den = n_ant * np.sin(0.5 * psi)
    af = np.where(np.abs(den) < 1e-8, 1.0, (num / np.where(np.abs(den) < 1e-8, 1.0, den)) ** 2)
    return elem_gain * af


def build_ula_kernel(w_u=0.5):
    """Build 256x256 Toeplitz coverage & utility matrix for the 4-panel ULA."""
    az = _BEAM_ABS_AZ
    gains = panel_array_gain_linear(az)  # (256_true_az, 256_beams)
    p_db = 10.0 * np.log10(np.maximum(gains, 1e-12))
    gap = p_db.max(1, keepdims=True) - p_db
    k3 = (gap <= 3.0).astype(np.float32)
    u15 = np.clip(1.0 - gap / 15.0, 0.0, 1.0).astype(np.float32)
    m_util = (1.0 - w_u) * k3 + w_u * u15
    return k3, u15, m_util


def simulate_drive(drive_id, env, sigma_p, p_blk, rng, n_frames=200):
    """Simulate one 200-frame 10 Hz dual-vehicle trajectory, GNSS tracks, and 256-beam powers."""
    dt = 0.1
    rx_pos = np.zeros((n_frames, 2), dtype=np.float64)
    tx_pos = np.zeros((n_frames, 2), dtype=np.float64)
    rx_hdg = np.zeros(n_frames, dtype=np.float64)

    if env == "urban":
        # Approach -> 5 s red-light stop -> accelerate & turn 45..90 deg -> cruise.
        v_init = rng.uniform(6.0, 10.0)
        v_post = rng.uniform(6.0, 11.0)
        turn_total = rng.choice([-1.0, 1.0]) * np.deg2rad(rng.uniform(45.0, 90.0))
        hdg = rng.uniform(-np.pi, np.pi)
        pos = np.array([0.0, 0.0])
        tx0 = pos + np.array([np.cos(hdg), np.sin(hdg)]) * rng.uniform(9.0, 13.0)
        tpos = tx0.copy()
        for t in range(n_frames):
            if t < 40:
                sp = v_init * max(0.0, 1.0 - t / 40.0)
                t_sp = v_init * max(0.0, 1.0 - t / 38.0)
                omega = 0.0
            elif t < 95:
                sp = 0.0
                t_sp = 0.0
                omega = 0.0
            elif t < 145:
                frac = (t - 95) / 50.0
                sp = v_post * frac
                t_sp = v_post * min(1.0, frac * 1.1)
                omega = turn_total / 5.0
            else:
                sp = v_post
                t_sp = v_post * rng.uniform(0.95, 1.05)
                omega = 0.0
            hdg = (hdg + omega * dt + np.pi) % (2.0 * np.pi) - np.pi
            pos = pos + sp * dt * np.array([np.cos(hdg), np.sin(hdg)])
            # Tx moves ahead along initial corridor then continues straight/mildly offset.
            t_hdg = hdg - turn_total * 0.25 if t >= 95 else hdg
            tpos = tpos + t_sp * dt * np.array([np.cos(t_hdg), np.sin(t_hdg)])
            rx_pos[t] = pos
            tx_pos[t] = tpos
            rx_hdg[t] = hdg
    else:
        # Highway overtaking: Rx at 16..22 m/s, Tx starts 35 m behind in adjacent lane and overtakes.
        v_rx = rng.uniform(16.0, 22.0)
        v_tx = v_rx + rng.uniform(5.0, 9.0)
        lane_off = rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 4.5)
        hdg0 = rng.uniform(-np.pi, np.pi)
        fwd = np.array([np.cos(hdg0), np.sin(hdg0)])
        side = np.array([-np.sin(hdg0), np.cos(hdg0)])
        for t in range(n_frames):
            # Mild highway curvature
            hdg = hdg0 + 0.03 * np.sin(2.0 * np.pi * t / n_frames)
            cur_fwd = np.array([np.cos(hdg), np.sin(hdg)])
            rx_pos[t] = (t * dt * v_rx) * fwd + 0.5 * side * np.sin(2.0 * np.pi * t / 120.0)
            tx_pos[t] = (-35.0 + t * dt * v_tx) * fwd + lane_off * side
            rx_hdg[t] = np.arctan2(cur_fwd[1], cur_fwd[0])

    # Correlated Gauss-Markov GNSS noise (rho = 0.9 at 10 Hz).
    rho_g = 0.9
    innov = np.sqrt(1.0 - rho_g ** 2) * sigma_p
    e_rx = np.zeros((n_frames, 2), dtype=np.float64)
    e_tx = np.zeros((n_frames, 2), dtype=np.float64)
    e_rx[0] = rng.normal(0.0, sigma_p, size=2)
    e_tx[0] = rng.normal(0.0, sigma_p, size=2)
    for t in range(1, n_frames):
        e_rx[t] = rho_g * e_rx[t - 1] + rng.normal(0.0, innov, size=2)
        e_tx[t] = rho_g * e_tx[t - 1] + rng.normal(0.0, innov, size=2)

    gps_rx = rx_pos + e_rx
    gps_tx = tx_pos + e_tx

    # 2-state Markov blockage process with steady-state probability p_blk.
    blocked = np.zeros(n_frames, dtype=bool)
    if p_blk > 0.0:
        p10 = 0.15  # mean blockage burst ~ 0.67 s
        p01 = p10 * p_blk / (1.0 - p_blk)
        st = rng.random() < p_blk
        for t in range(n_frames):
            blocked[t] = st
            st = (rng.random() >= p10) if st else (rng.random() < p01)

    # Channel power profiles (P_tx = 23 dBm, array gain + multipath + shadowing).
    delta_true = tx_pos - rx_pos
    dist_true = np.linalg.norm(delta_true, axis=1)
    az_world = np.arctan2(delta_true[:, 1], delta_true[:, 0])
    rel_az_los = (az_world - rx_hdg + np.pi) % (2.0 * np.pi) - np.pi

    shadow = np.zeros(n_frames)
    for t in range(1, n_frames):
        shadow[t] = 0.92 * shadow[t - 1] + np.sqrt(1.0 - 0.92 ** 2) * 3.0 * rng.normal()
    pl_los = path_loss_db(dist_true, env=env, blocked=blocked, shadow_db=shadow)

    # 2 multipath scatterers (specular -10 dB, diffuse -14 dB relative to unblocked LoS).
    pl_unblk = path_loss_db(dist_true, env=env, blocked=False, shadow_db=shadow)
    g_los = (10.0 ** ((23.0 - pl_los) / 10.0))[:, None] * panel_array_gain_linear(rel_az_los)
    az_mp1 = (rel_az_los + np.deg2rad(rng.uniform(25.0, 65.0)) + np.pi) % (2.0 * np.pi) - np.pi
    az_mp2 = (rel_az_los - np.deg2rad(rng.uniform(35.0, 95.0)) + np.pi) % (2.0 * np.pi) - np.pi
    g_mp1 = (10.0 ** ((23.0 - pl_unblk - 10.0) / 10.0))[:, None] * panel_array_gain_linear(az_mp1)
    g_mp2 = (10.0 ** ((23.0 - pl_unblk - 14.0) / 10.0))[:, None] * panel_array_gain_linear(az_mp2)
    p_lin = np.maximum(g_los + g_mp1 + g_mp2, 1e-16)
    p_db = 10.0 * np.log10(p_lin)

    return dict(
        drive_id=drive_id,
        env=env,
        p_db=p_db.astype(np.float32),
        gps_rx=gps_rx,
        gps_tx=gps_tx,
        rx_pos=rx_pos,
        tx_pos=tx_pos,
        rx_hdg_true=rx_hdg,
        dist_true=dist_true,
        blocked=blocked,
    )


def _az_to_spread5(az_rad):
    """Map predicted relative azimuth(s) to 5 beams with (-4, -2, 0, +2, +4) spacing."""
    cd = np.abs((np.asarray(az_rad)[:, None] - _BEAM_ABS_AZ[None, :] + np.pi) % (2.0 * np.pi) - np.pi)
    c = cd.argmin(1)
    offs = np.array([-4, -2, 0, 2, 4])
    return (c[:, None] + offs[None, :]) % 256


def _cartesian_imm_heading(gps_rx, sigma_gps=0.75, v_0=2.0, v_scale=0.35,
                           r_anchor=3.0, rho_0=0.999, rho_1=0.20, kappa_max=50.0,
                           sig_p_arr=None):
    """Causal 2-mode adaptive circular heading filter in Cartesian (x, y) meters.

    When sig_p_arr is provided, subtracts the causal 2*sigma_p noise floor over 1 s windows
    to suppress GNSS-jitter false motion and over-diffusion on stationary stops.
    """
    n = len(gps_rx)
    psi = np.zeros(n, dtype=np.float64)
    kappa = np.full(n, 0.25, dtype=np.float64)
    speed_est = np.zeros(n, dtype=np.float64)
    omega_est = np.zeros(n, dtype=np.float64)

    anchor = gps_rx[0].copy()
    m_vec = np.zeros(2, dtype=np.float64)
    v_smooth = 0.0
    prev_seg = 0.0

    for k in range(n):
        d2 = gps_rx[k] - gps_rx[max(0, k - 2)]
        d2_m = np.linalg.norm(d2)
        d10 = gps_rx[k] - gps_rx[max(0, k - 10)]
        d10_m = np.linalg.norm(d10)

        if sig_p_arr is not None:
            sp_k = float(sig_p_arr[k])
            dt10 = max(0.1 * (k - max(0, k - 10)), 0.1)
            v_clean = max(d10_m - 2.0 * sp_k, 0.0) / dt10
            if k > 0:
                v_smooth = 0.75 * v_smooth + 0.25 * v_clean
            speed_est[k] = v_smooth
            seg_hdg = np.arctan2(d10[1], d10[0]) if d10_m > 2.0 * sp_k else prev_seg
            prev_seg = seg_hdg

            p_move = 1.0 / (1.0 + np.exp(-np.clip((v_smooth - v_0) / v_scale, -20.0, 20.0)))
            rho = (1.0 - p_move) * rho_0 + p_move * rho_1
            m_vec *= rho

            r_anc = max(r_anchor, 3.0 * sp_k)
            da = gps_rx[k] - anchor
            da_m = np.linalg.norm(da)
            if da_m >= r_anc and da_m > 0.0:
                m_vec += min((da_m / max(sp_k, 0.25)) ** 2, 25.0) * (da / da_m)
                anchor = gps_rx[k].copy()
            if d10_m >= max(0.8, 2.0 * sp_k):
                m_vec += p_move * min((d10_m / max(sp_k, 0.25)) ** 2, 25.0) * (d10 / d10_m)
        else:
            if k > 0:
                v_inst = d2_m / (0.1 * (k - max(0, k - 2)))
                v_smooth = 0.7 * v_smooth + 0.3 * v_inst
            speed_est[k] = v_smooth
            seg_hdg = np.arctan2(d2[1], d2[0]) if d2_m > 1e-6 else prev_seg
            prev_seg = seg_hdg

            p_move = 1.0 / (1.0 + np.exp(-np.clip((v_smooth - v_0) / v_scale, -20.0, 20.0)))
            rho = (1.0 - p_move) * rho_0 + p_move * rho_1
            m_vec *= rho

            da = gps_rx[k] - anchor
            da_m = np.linalg.norm(da)
            if da_m >= r_anchor and da_m > 0.0:
                m_vec += min((da_m / sigma_gps) ** 2, 25.0) * (da / da_m)
                anchor = gps_rx[k].copy()

            if v_smooth >= 1.2 and d2_m >= 0.25:
                m_vec += p_move * min((d2_m / sigma_gps) ** 2, 25.0) * (d2 / d2_m)

            if d10_m >= 0.8:
                m_vec += p_move * min((d10_m / sigma_gps) ** 2, 25.0) * (d10 / d10_m)

        nm = np.linalg.norm(m_vec)
        if nm > kappa_max:
            m_vec *= kappa_max / nm
            nm = kappa_max
        if nm > 1e-6:
            psi_imm = np.arctan2(m_vec[1], m_vec[0])
            move_ok = (v_smooth >= 3.0 and d10_m > 2.5 * float(sig_p_arr[k])) if sig_p_arr is not None else (v_smooth >= 2.5 and d2_m > 0.25)
            if move_ok:
                u_i = np.array([np.cos(psi_imm), np.sin(psi_imm)])
                u_s = np.array([np.cos(seg_hdg), np.sin(seg_hdg)])
                u_m = (1.0 - p_move) * u_i + p_move * u_s
                psi_imm = np.arctan2(u_m[1], u_m[0])
            psi[k] = psi_imm
            kappa[k] = max(nm, 0.25)
        else:
            psi[k] = seg_hdg
            kappa[k] = 0.25
        if k >= 5:
            d_psi = (psi[k] - psi[k - 5] + np.pi) % (2.0 * np.pi) - np.pi
            omega_est[k] = p_move * abs(d_psi) / 0.5
    return psi, kappa, speed_est, omega_est


def _run_bayes_tracker_grid(
    n_drives,
    n_frames,
    p_all,
    spd_del,
    rng_del,
    omg_del,
    rel_imm,
    kap_del,
    sig_p_del,
    k3_ula,
    m_util,
    sigma_p_mult=3.0,
    sigma_rf0=1.2,
    c_lag_sim=0.5,
    sigma_lik_sim=2.0,
    sigma_g_sim=6.0,
    run_crc=True,
    use_gpu=True,
):
    """Run closed-loop IMM-Bayes (+ optional Online CRC) on a batch of simulated drives."""
    cd_imm = np.abs((rel_imm[:, :, None] - _BEAM_ABS_AZ[None, None, :] + np.pi) % (2.0 * np.pi) - np.pi)
    beam_idx_dist = cd_imm * (256.0 / (2.0 * np.pi))
    sigma_theta = 1.0 / np.sqrt(np.maximum(kap_del, 0.25)) + (sigma_p_mult * sig_p_del) / np.maximum(rng_del, 3.0)
    sigma_beam = np.sqrt(4.5 ** 2 + (0.65 * (256.0 / (2.0 * np.pi)) * sigma_theta) ** 2)
    log_w = -0.5 * (beam_idx_dist / sigma_beam[:, :, None]) ** 2
    log_w -= log_w.max(2, keepdims=True)
    b_imm = np.exp(log_w)
    b_imm = b_imm / b_imm.sum(2, keepdims=True) + (1e-5 / 256.0)
    b_imm /= b_imm.sum(2, keepdims=True)

    gps_picks = submodular_greedy_select(
        b_imm.reshape(-1, 256), m_util, k=5, use_gpu=use_gpu
    ).reshape(n_drives, n_frames, 5)

    init5 = np.array([30, 31, 32, 33, 34])
    idx_grid = np.arange(256)[None, :, None]
    beam_per_rad = 256.0 / (2.0 * np.pi)
    noise_dbm = -88.0
    t_eval = np.arange(27, n_frames)
    pm_del = 1.0 / (1.0 + np.exp(-np.clip((spd_del - 1.0) / 0.5, -20.0, 20.0)))

    bayes_map = {}
    crc_map = {}
    for lag in LAGS:
        bay = np.tile(init5, (n_drives, n_frames, 1))
        belief = np.full((n_drives, n_frames, 256), 1.0 / 256.0, dtype=np.float64)
        dt_lag = lag * 0.1

        crc_picks = np.full((n_drives, n_frames, 8), -1, dtype=int)
        crc_picks[:, :, :5] = init5
        crc_bel = np.full((n_drives, n_frames, 256), 1.0 / 256.0, dtype=np.float64)
        alpha, gamma = 0.05, 0.05
        tau = np.full(n_drives, alpha, dtype=np.float64)
        crc_out_hist = np.zeros((n_drives, n_frames), dtype=np.float64)
        crc_k_mat = np.full((n_drives, n_frames), 5, dtype=int)
        crc_gap_mat = np.zeros((n_drives, n_frames), dtype=np.float64)
        crc_snr_mat = np.zeros((n_drives, n_frames), dtype=np.float64)

        def _bayes_step(bel_prev, prev_beams, obs_vals, valid_mask, t_idx):
            obs_m = np.where(valid_mask, obs_vals, -1e9)
            obs_max = obs_m.max(1, keepdims=True)
            w_obs = np.where(valid_mask, np.exp(np.clip((obs_m - obs_max) / 2.0, -30.0, 0.0)), 0.0)
            w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
            obs_med = np.array([np.median(obs_vals[i, valid_mask[i]]) for i in range(n_drives)])
            margin = obs_max[:, 0] - obs_med

            ang_floor = 0.0009 + 0.0391 * pm_del[:, t_idx]
            ang_rate = np.sqrt((spd_del[:, t_idx] / np.maximum(rng_del[:, t_idx], 5.0)) ** 2 + omg_del[:, t_idx] ** 2 + ang_floor)
            sigma_diff = np.sqrt(sigma_rf0 ** 2 + c_lag_sim * (dt_lag * beam_per_rad * ang_rate) ** 2)
            b_pred = _circular_diffuse(bel_prev, sigma_diff)

            prev_safe = np.maximum(prev_beams, 0)
            cd = np.abs(idx_grid - prev_safe[:, None, :])
            cd = np.minimum(cd, 256 - cd)
            eps_rf = np.where(margin < 1.0, 0.15, 0.02)[:, None]
            lik = eps_rf + (np.exp(-0.5 * (cd / sigma_lik_sim) ** 2) * w_obs[:, None, :]).sum(2)
            b_rf = b_pred * lik
            b_rf /= np.maximum(b_rf.sum(1, keepdims=True), 1e-12)

            if t_idx >= 27:
                d_innov = np.abs(b_rf.argmax(1) - b_imm[:, t_idx].argmax(1))
                d_innov = np.minimum(d_innov, 256 - d_innov)
                clear_rf = (margin > 2.5) & (sigma_diff < 10.0)
                gate = np.where(clear_rf, np.exp(-0.5 * (d_innov / sigma_g_sim) ** 2), 1.0)
                prec_rf = np.where(margin < 1.0, 0.35, 1.0) / (sigma_diff ** 2 + 4.0)
                prec_gps = gate / (sigma_beam[:, t_idx] ** 2 + 4.0)
                w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
                b_fused = (1.0 - w_gps) * b_rf + w_gps * b_imm[:, t_idx]
                b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
                return b_fused
            return b_rf

        for t in range(lag, n_frames):
            prev_b = bay[:, t - lag]
            obs_b = np.take_along_axis(p_all[:, t - lag], prev_b, axis=1)
            b_fused = _bayes_step(belief[:, t - lag], prev_b, obs_b, np.ones_like(prev_b, dtype=bool), t)
            belief[:, t] = b_fused
            bay[:, t] = submodular_greedy_select(b_fused, m_util, k=5, use_gpu=use_gpu)

            if run_crc:
                prev_crc = crc_picks[:, t - lag]
                val_crc = prev_crc >= 0
                obs_crc = np.take_along_axis(p_all[:, t - lag], np.maximum(prev_crc, 0), axis=1)
                b_crc = _bayes_step(crc_bel[:, t - lag], prev_crc, obs_crc, val_crc, t)
                crc_bel[:, t] = b_crc

                if t >= 27:
                    if (t - lag) >= 27:
                        tau = np.clip(tau + gamma * (alpha - crc_out_hist[:, t - lag]), 0.0, 1.0)
                    ordered = submodular_greedy_select(b_crc, k3_ula, k=8, use_gpu=use_gpu)
                    cur = np.zeros((n_drives, 256), dtype=np.float64)
                    cum_risk = np.empty((n_drives, 8), dtype=np.float64)
                    for m in range(8):
                        cur = np.maximum(cur, k3_ula[:, ordered[:, m]].T)
                        cum_risk[:, m] = 1.0 - (b_crc * cur).sum(1)
                    crc_picks[:, t, :] = -1
                    for d_i in range(n_drives):
                        qual = np.flatnonzero(cum_risk[d_i] <= tau[d_i])
                        kt = int(qual[0] + 1) if len(qual) else 8
                        chosen = ordered[d_i, :kt]
                        crc_picks[d_i, t, :kt] = chosen
                        crc_k_mat[d_i, t] = kt
                        sel_p = float(p_all[d_i, t, chosen].max())
                        crc_gap_mat[d_i, t] = float(p_all[d_i, t].max() - sel_p)
                        sn = sel_p - noise_dbm
                        crc_snr_mat[d_i, t] = sn
                        crc_out_hist[d_i, t] = 1.0 if sn < 0.0 else 0.0
                else:
                    crc_picks[:, t, :] = -1
                    crc_picks[:, t, :5] = submodular_greedy_select(b_crc, m_util, k=5, use_gpu=use_gpu)

        bayes_map[lag] = bay
        if run_crc:
            crc_map[lag] = (
                crc_k_mat[:, t_eval],
                crc_gap_mat[:, t_eval],
                crc_snr_mat[:, t_eval],
                crc_out_hist[:, t_eval],
            )
    return gps_picks, bayes_map, crc_map


def _simulate_batch(sigma_p, p_blk, n_drives, seed):
    """Simulate a batch of drives and compute causal GPS/IMM features."""
    rng = np.random.default_rng(seed)
    n_frames = 200
    drives = [
        simulate_drive(i, "urban" if i < n_drives // 2 else "highway", sigma_p, p_blk, rng, n_frames)
        for i in range(n_drives)
    ]

    p_all = np.stack([dr["p_db"] for dr in drives], axis=0)
    gps_rx = np.stack([dr["gps_rx"] for dr in drives], axis=0)
    gps_tx = np.stack([dr["gps_tx"] for dr in drives], axis=0)
    rx_true = np.stack([dr["rx_pos"] for dr in drives], axis=0)
    hdg_true = np.stack([dr["rx_hdg_true"] for dr in drives], axis=0)

    v_true_seg = np.linalg.norm(np.diff(rx_true, axis=1, prepend=rx_true[:, :1]) / 0.1, axis=2)
    true_speed = np.zeros((n_drives, n_frames))
    true_crossing = np.zeros((n_drives, n_frames), dtype=bool)
    for t in range(16, n_frames):
        w_t = v_true_seg[:, t - 14 : t + 1 : 2]
        true_speed[:, t] = w_t.mean(1)
        true_crossing[:, t] = (w_t.min(1) < 3.0) & (w_t.max(1) >= 3.0)

    v_rx_raw = (gps_rx[:, 2:] - gps_rx[:, :-2]) / 0.2
    v_rx = np.pad(v_rx_raw, ((0, 0), (2, 0), (0, 0)), mode="edge")
    v_rx_1s = np.pad((gps_rx[:, 10:] - gps_rx[:, :-10]) / 1.0, ((0, 0), (10, 0), (0, 0)), mode="edge")
    v_tx_1s = np.pad((gps_tx[:, 10:] - gps_tx[:, :-10]) / 1.0, ((0, 0), (10, 0), (0, 0)), mode="edge")
    seg_speed = np.linalg.norm(v_rx, axis=2)
    hdg_raw = np.arctan2(v_rx[:, :, 1], v_rx[:, :, 0])

    mean_speed = np.zeros((n_drives, n_frames))
    for t in range(16, n_frames):
        mean_speed[:, t] = seg_speed[:, t - 14 : t + 1 : 2].mean(1)

    hdg_hold = hdg_raw.copy()
    for d_i in range(n_drives):
        anchor = gps_rx[d_i, 0].copy()
        last = None
        for t in range(n_frames):
            da = gps_rx[d_i, t] - anchor
            if np.linalg.norm(da) >= 3.0:
                last = np.arctan2(da[1], da[0])
                anchor = gps_rx[d_i, t].copy()
            if mean_speed[d_i, t] < 3.0 and last is not None:
                hdg_hold[d_i, t] = last

    # Causal GNSS RMS jitter estimator (computed first for noise-envelope kinematic filtering).
    d2_rx = gps_rx[:, 2:] - 2.0 * gps_rx[:, 1:-1] + gps_rx[:, :-2]
    d2_sq = np.pad((d2_rx ** 2).sum(axis=2), ((0, 0), (2, 0)), mode="edge")
    ema_sq = np.zeros_like(d2_sq)
    ema_sq[:, 0] = d2_sq[:, 0]
    for t in range(1, n_frames):
        ema_sq[:, t] = 0.90 * ema_sq[:, t - 1] + 0.10 * d2_sq[:, t]
    sigma_p_hat = np.clip(np.sqrt(ema_sq / 0.84), 0.2, 3.5)

    hdg_imm = np.zeros_like(hdg_raw)
    kappa_imm = np.zeros_like(hdg_raw)
    spd_imm = np.zeros_like(hdg_raw)
    omega_imm = np.zeros_like(hdg_raw)
    for d_i in range(n_drives):
        psi, kap, sp_out, om = _cartesian_imm_heading(gps_rx[d_i], sig_p_arr=sigma_p_hat[d_i])
        hdg_imm[d_i] = psi
        kappa_imm[d_i] = kap
        spd_imm[d_i] = sp_out
        omega_imm[d_i] = om

    hdg_imu = hdg_true + rng.normal(0.0, np.deg2rad(2.0), size=hdg_true.shape)
    spd_tx_1s = np.linalg.norm(v_tx_1s, axis=2)

    # Baseline hold_gps & raw_gps relative bearings (unchanged)
    v_rx_base = v_rx_1s * np.clip((mean_speed - 1.0) / 2.0, 0.0, 1.0)[:, :, None]
    v_tx_base = v_tx_1s * np.clip((spd_tx_1s - 1.5) / 2.0, 0.0, 1.0)[:, :, None]
    delta_base = (gps_tx + 2.4 * v_tx_base) - (gps_rx + 2.4 * v_rx_base)
    bear_base = np.arctan2(delta_base[:, :, 1], delta_base[:, :, 0])

    # Noise-envelope kinematic velocity gating & causal bearing filter for AC-GPS / AC-Bayes
    spd_tx_clean = np.maximum(spd_tx_1s - 2.0 * sigma_p_hat, 0.0)
    v_rx_eff = v_rx_1s * np.clip((spd_imm - 1.0) / 2.0, 0.0, 1.0)[:, :, None]
    v_tx_eff = v_tx_1s * np.clip((spd_tx_clean - 1.0) / 2.0, 0.0, 1.0)[:, :, None]
    raw_delta = (gps_tx + 2.4 * v_tx_eff) - (gps_rx + 2.4 * v_rx_eff)
    rel_speed = np.linalg.norm(v_tx_eff - v_rx_eff, axis=2)

    sm_delta = np.zeros_like(raw_delta)
    sm_delta[:, 0] = raw_delta[:, 0]
    for t in range(1, n_frames):
        pm_rel = 1.0 / (
            1.0 + np.exp(-np.clip((np.maximum(spd_imm[:, t], spd_tx_clean[:, t]) - 1.5) / 0.5, -20.0, 20.0))
        )
        alpha_d = (0.08 * (1.0 - pm_rel) + 0.85 * pm_rel)[:, None]
        sm_delta[:, t] = (1.0 - alpha_d) * sm_delta[:, t - 1] + alpha_d * raw_delta[:, t]
    bear_imm = np.arctan2(sm_delta[:, :, 1], sm_delta[:, :, 0])
    range_gps = np.maximum(np.linalg.norm(sm_delta, axis=2), 3.0)

    def _rel_at_lag24(bear_arr, hdg_arr):
        rel = np.zeros((n_drives, n_frames))
        rel[:, 24:] = (bear_arr[:, :-24] - hdg_arr[:, :-24] + np.pi) % (2.0 * np.pi) - np.pi
        return rel

    rel_raw = _rel_at_lag24(bear_base, hdg_raw)
    rel_hold = _rel_at_lag24(bear_base, hdg_hold)
    rel_imm = _rel_at_lag24(bear_imm, hdg_imm)
    rel_imu = _rel_at_lag24(bear_base, hdg_imu)
    kap_del = np.pad(kappa_imm[:, :-24], ((0, 0), (24, 0)), mode="edge")
    spd_del = np.pad(rel_speed[:, :-24], ((0, 0), (24, 0)), mode="edge")
    rng_del = np.pad(range_gps[:, :-24], ((0, 0), (24, 0)), mode="edge")
    omg_del = np.pad(omega_imm[:, :-24], ((0, 0), (24, 0)), mode="edge")
    sig_p_del = np.pad(sigma_p_hat[:, :-24], ((0, 0), (24, 0)), mode="edge")

    return dict(
        n_drives=n_drives,
        n_frames=n_frames,
        p_all=p_all,
        true_speed=true_speed,
        true_crossing=true_crossing,
        rel_raw=rel_raw,
        rel_hold=rel_hold,
        rel_imm=rel_imm,
        rel_imu=rel_imu,
        kap_del=kap_del,
        spd_del=spd_del,
        rng_del=rng_del,
        omg_del=omg_del,
        sig_p_del=sig_p_del,
    )


def tune_on_separate_split(use_gpu=True):
    """Select simulator fusion params strictly on an independent 16-drive tuning seed (202601)."""
    tune_batches = {
        p_blk: _simulate_batch(0.75, p_blk, n_drives=16, seed=202601 + int(round(100 * p_blk)))
        for p_blk in (0.0, 0.25)
    }
    kernels_by_wu = {wu: build_ula_kernel(w_u=wu) for wu in (0.25, 0.50)}
    grid = [
        dict(sigma_p_mult=sp, c_lag_sim=cl, sigma_lik_sim=sl, w_u_sim=wu)
        for sp in (1.414, 3.0)
        for cl in (0.5, 1.5)
        for sl in (2.0, 3.0)
        for wu in (0.25, 0.50)
    ]

    best_cfg, best_obj = None, -1e9
    records = []
    t_eval = np.arange(27, 200)
    for idx_c, cfg in enumerate(grid):
        k3_ula, _, m_util = kernels_by_wu[cfg["w_u_sim"]]
        scores = []
        for p_blk, bt in tune_batches.items():
            _, bmap, _ = _run_bayes_tracker_grid(
                bt["n_drives"],
                bt["n_frames"],
                bt["p_all"],
                bt["spd_del"],
                bt["rng_del"],
                bt["omg_del"],
                bt["rel_imm"],
                bt["kap_del"],
                bt["sig_p_del"],
                k3_ula,
                m_util,
                sigma_p_mult=cfg["sigma_p_mult"],
                sigma_rf0=1.2 if cfg["c_lag_sim"] == 0.5 else 2.0,
                c_lag_sim=cfg["c_lag_sim"],
                sigma_lik_sim=cfg["sigma_lik_sim"],
                sigma_g_sim=6.0 if cfg["sigma_lik_sim"] == 2.0 else 10.0,
                run_crc=False,
                use_gpu=use_gpu,
            )
            p_eval = bt["p_all"][:, t_eval]
            best_eval = p_eval.max(2)
            for lag in LAGS:
                sel_p = np.take_along_axis(p_eval, bmap[lag][:, t_eval], axis=2).max(2)
                gap = best_eval - sel_p
                cov = float(100.0 * (gap <= 3.0).mean())
                loss = float(gap.mean())
                scores.append(cov - 2.0 * loss)
        obj = float(np.mean(scores))
        records.append(dict(idx=idx_c, **cfg, tune_obj=obj))
        if obj > best_obj:
            best_obj = obj
            best_cfg = cfg

    choice = dict(tune_seed=202601, tune_n_drives=16, test_seed=202699, test_n_drives=48, selected_cfg=best_cfg, tune_obj=best_obj, grid=records)
    (OUT / "sim_3gpp_choice.json").write_text(json.dumps(choice, indent=2))
    print(f"3GPP Tune Split (16 drives, seed=202601) selected: {best_cfg} (obj={best_obj:.3f})", flush=True)
    return best_cfg


def evaluate_condition(sigma_p, p_blk, tuned_cfg, n_drives=48, seed=202699, use_gpu=True):
    """Evaluate zero-tuning frozen DeepSense params AND split-tuned params on unseen test drives."""
    bt = _simulate_batch(sigma_p, p_blk, n_drives=n_drives, seed=seed)
    n_frames = bt["n_frames"]
    t_eval = np.arange(27, n_frames)
    p_all = bt["p_all"]

    picks_map = {}
    picks_map["raw_gps"] = np.stack([_az_to_spread5(bt["rel_raw"][:, t]) for t in range(n_frames)], axis=1)
    picks_map["hold_gps"] = np.stack([_az_to_spread5(bt["rel_hold"][:, t]) for t in range(n_frames)], axis=1)
    picks_map["imu_gps"] = np.stack([_az_to_spread5(bt["rel_imu"][:, t]) for t in range(n_frames)], axis=1)

    init5 = np.array([30, 31, 32, 33, 34])
    for lag in LAGS:
        cold = np.tile(init5, (n_drives, n_frames, 1))
        hyb = np.tile(init5, (n_drives, n_frames, 1))
        for t in range(lag, n_frames):
            obs_c = np.take_along_axis(p_all[:, t - lag], cold[:, t - lag], axis=1)
            w_c = cold[np.arange(n_drives), t - lag, obs_c.argmax(1)]
            cold[:, t] = local(w_c, 5)

            obs_h = np.take_along_axis(p_all[:, t - lag], hyb[:, t - lag], axis=1)
            w_h = hyb[np.arange(n_drives), t - lag, obs_h.argmax(1)]
            hyb[:, t] = merge(local(w_h, 3), picks_map["hold_gps"][:, t], 5)
        picks_map[f"cold_rf{lag}"] = cold
        picks_map[f"fixed_hybrid{lag}"] = hyb

    # 1. Exact frozen DeepSense-V2V hyperparameters (zero 3GPP tuning: sigma_p_mult=sqrt(2), c_lag=1.5, sigma_lik=3.0, sigma_g=10.0, w_u=0.50).
    k3_frz, _, m_frz = build_ula_kernel(w_u=0.50)
    _, frz_map, _ = _run_bayes_tracker_grid(
        n_drives, n_frames, p_all, bt["spd_del"], bt["rng_del"], bt["omg_del"],
        bt["rel_imm"], bt["kap_del"], np.full_like(bt["sig_p_del"], 0.35),
        k3_frz, m_frz,
        sigma_p_mult=np.sqrt(2.0), sigma_rf0=2.0, c_lag_sim=1.5, sigma_lik_sim=3.0, sigma_g_sim=10.0,
        run_crc=False, use_gpu=use_gpu,
    )
    for lag in LAGS:
        picks_map[f"imm_bayes_frozen{lag}"] = frz_map[lag]

    # 2. Split-tuned parameters (selected strictly on independent seed=202601 16-drive split).
    k3_tun, _, m_tun = build_ula_kernel(w_u=tuned_cfg["w_u_sim"])
    gps_picks, tun_map, crc_results = _run_bayes_tracker_grid(
        n_drives, n_frames, p_all, bt["spd_del"], bt["rng_del"], bt["omg_del"],
        bt["rel_imm"], bt["kap_del"], bt["sig_p_del"],
        k3_tun, m_tun,
        sigma_p_mult=tuned_cfg["sigma_p_mult"],
        sigma_rf0=1.2 if tuned_cfg["c_lag_sim"] == 0.5 else 2.0,
        c_lag_sim=tuned_cfg["c_lag_sim"],
        sigma_lik_sim=tuned_cfg["sigma_lik_sim"],
        sigma_g_sim=6.0 if tuned_cfg["sigma_lik_sim"] == 2.0 else 10.0,
        run_crc=True, use_gpu=use_gpu,
    )
    picks_map["imm_gps"] = gps_picks
    for lag in LAGS:
        picks_map[f"imm_bayes{lag}"] = tun_map[lag]

    noise_dbm = -88.0
    p_eval = p_all[:, t_eval]
    spd_eval = bt["true_speed"][:, t_eval]
    cross_eval = bt["true_crossing"][:, t_eval]
    best_eval = p_eval.max(2)

    groups = {
        "all": np.ones(spd_eval.shape, dtype=bool),
        "slow": spd_eval < 0.5,
        "mid": (spd_eval >= 0.5) & (spd_eval < 3.0),
        "moving": spd_eval >= 3.0,
        "crossing": cross_eval,
    }

    rows = []
    for method, arr in picks_map.items():
        ids = arr[:, t_eval]
        sel_p = np.take_along_axis(p_eval, ids, axis=2).max(2)
        gap = best_eval - sel_p
        snr = sel_p - noise_dbm
        for grp, msk in groups.items():
            g = gap[msk]
            sn = snr[msk]
            cov = float(100.0 * (g <= 3.0).mean())
            loss = float(g.mean())
            rows.append(
                dict(
                    sigma_p=sigma_p,
                    p_blk=p_blk,
                    group=grp,
                    method=method,
                    n=int(msk.sum()),
                    cov_pct=cov,
                    loss_db=loss,
                    severe_pct=float(100.0 * (g > 10.0).mean()),
                    score=cov - 2.0 * loss,
                    outage_pct=float(100.0 * (sn < 0.0).mean()),
                    eta_bps_hz=float((0.995 * np.log2(1.0 + 10.0 ** (sn / 10.0))).mean()),
                    mean_k=5.0,
                )
            )

    for lag in LAGS:
        k_mat, gap_mat, snr_mat, out_mat = crc_results[lag]
        for grp, msk in groups.items():
            g = gap_mat[msk]
            sn = snr_mat[msk]
            km = k_mat[msk]
            cov = float(100.0 * (g <= 3.0).mean())
            loss = float(g.mean())
            rows.append(
                dict(
                    sigma_p=sigma_p,
                    p_blk=p_blk,
                    group=grp,
                    method=f"imm_crc{lag}",
                    n=int(msk.sum()),
                    cov_pct=cov,
                    loss_db=loss,
                    severe_pct=float(100.0 * (g > 10.0).mean()),
                    score=cov - 2.0 * loss,
                    outage_pct=float(100.0 * out_mat[msk].mean()),
                    eta_bps_hz=float(((1.0 - 0.001 * km) * np.log2(1.0 + 10.0 ** (sn / 10.0))).mean()),
                    mean_k=float(km.mean()),
                )
            )

    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tuned_cfg = tune_on_separate_split()

    frames = []
    for p_blk in (0.0, 0.25):
        for sigma_p in (0.25, 0.75, 1.5, 2.5):
            df = evaluate_condition(sigma_p, p_blk, tuned_cfg, n_drives=48, seed=202699)
            frames.append(df)
            sub = df[df.group == "all"].set_index("method")
            print(
                f"sigma_p={sigma_p:.2f}, p_blk={p_blk:.2f} | "
                f"raw={sub.loc['raw_gps','cov_pct']:.1f}% hold={sub.loc['hold_gps','cov_pct']:.1f}% "
                f"imm_gps={sub.loc['imm_gps','cov_pct']:.1f}% "
                f"frz_b1={sub.loc['imm_bayes_frozen1','cov_pct']:.1f}% "
                f"tun_b1={sub.loc['imm_bayes1','cov_pct']:.1f}% "
                f"hyb1={sub.loc['fixed_hybrid1','cov_pct']:.1f}%",
                flush=True,
            )

    all_df = pd.concat(frames, ignore_index=True)
    ref = all_df[(all_df.sigma_p == 0.75) & (all_df.p_blk == 0.25)].copy()
    phase = all_df[all_df.group == "all"].copy()

    ref.to_csv(OUT / "sim_3gpp_summary.csv", index=False)
    phase.to_csv(OUT / "sim_3gpp_phase.csv", index=False)

    print("\n=== 3GPP TR 37.885 Held-Out Test Summary (seed=202699, sigma_p=0.75m, p_blk=0.25) ===")
    piv_cov = ref.pivot(index="method", columns="group", values="cov_pct")[
        ["all", "slow", "mid", "moving", "crossing"]
    ]
    piv_loss = ref.pivot(index="method", columns="group", values="loss_db")[["all"]]
    out = piv_cov.join(piv_loss.rename(columns={"all": "all_loss_dB"})).round(2)
    print(out.to_string())


if __name__ == "__main__":
    main()
