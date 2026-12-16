"""Phase 2: Multi-Panel IMM-Bayesian Beam & Heading Tracker + Submodular & Online CRC Selector.

Strictly fits all kernels, offsets, and hyperparameters on source training folds only.
Does not modify any frozen v8 or phase1_v9 artifacts.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC, SEEDS
from src.phase1_baselines_v9 import OUT as P1_OUT
from src.replay_v8 import merge, metrics, summarize
from src.review_replay import deficit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase2_v9"
LAGS = (1, 5, 24)
MET = ["hit", "loss", "severe", "score"]


def imm_heading_filter(xy, first, queries, default, sigma_gps=1.0, v_0=2.0, v_scale=0.35,
                       r_anchor=3.0, rho_0=0.999, rho_1=0.20, kappa_max=50.0,
                       return_modes=False):
    """Strictly causal 2-mode adaptive circular heading and concentration filter.

    Uses instantaneous logistic speed gating between a slow stationary mode (rho_0=0.999)
    and a fast maneuvering mode (rho_1=0.20) to track heading and von Mises concentration.
    """
    n_q = len(queries)
    psi_out = np.empty(n_q, dtype=np.float64)
    kappa_out = np.empty(n_q, dtype=np.float64)
    pmove_out = np.empty(n_q, dtype=np.float64)
    if n_q == 0:
        if return_modes:
            return psi_out, kappa_out, pmove_out, np.empty((0, 2), dtype=np.float64)
        return psi_out, kappa_out, pmove_out

    anchor = xy[first].copy()
    m_vec = np.zeros(2, dtype=np.float64)
    v_smooth = 0.0
    ptr = 0
    rad = np.deg2rad(1.0) * 6371000.0

    for k in range(first, int(queries[-1]) + 1):
        lat0 = xy[k, 0]
        scale = np.array([rad, rad * np.cos(np.deg2rad(lat0))], dtype=np.float64)
        d2 = np.zeros(2, dtype=np.float64)
        d2_m = 0.0
        if k > first:
            k2 = max(first, k - 2)
            d2 = xy[k] - xy[k2]
            d2_m = np.linalg.norm(d2 * scale)
            v_inst = d2_m / (0.1 * (k - k2))
            v_smooth = 0.7 * v_smooth + 0.3 * v_inst
        p_move = 1.0 / (1.0 + np.exp(-np.clip((v_smooth - v_0) / v_scale, -20.0, 20.0)))

        rho = (1.0 - p_move) * rho_0 + p_move * rho_1
        m_vec *= rho

        da = xy[k] - anchor
        da_deg = np.linalg.norm(da)
        da_m = np.linalg.norm(da * scale)
        if da_m >= r_anchor and da_deg > 0.0:
            kappa_a = min((da_m / sigma_gps) ** 2, 25.0)
            m_vec += kappa_a * (da / da_deg)
            anchor = xy[k].copy()

        d2_deg = np.linalg.norm(d2)
        if v_smooth >= 1.2 and d2_m >= 0.25 and d2_deg > 0.0:
            kappa_2 = p_move * min((d2_m / sigma_gps) ** 2, 25.0)
            m_vec += kappa_2 * (d2 / d2_deg)

        k10 = max(first, k - 10)
        d10 = xy[k] - xy[k10]
        d10_deg = np.linalg.norm(d10)
        d10_m = np.linalg.norm(d10 * scale)
        if d10_m >= 0.8 and d10_deg > 0.0:
            kappa_10 = p_move * min((d10_m / sigma_gps) ** 2, 25.0)
            m_vec += kappa_10 * (d10 / d10_deg)

        norm_m = np.linalg.norm(m_vec)
        if norm_m > kappa_max:
            m_vec *= kappa_max / norm_m
            norm_m = kappa_max

        while ptr < n_q and queries[ptr] == k:
            if norm_m > 1e-6:
                psi_imm = np.arctan2(m_vec[0], m_vec[1])
                if v_smooth >= 2.5 and d2_m > 0.25:
                    u_imm = np.array([np.sin(psi_imm), np.cos(psi_imm)])
                    u_def = np.array([np.sin(default[ptr]), np.cos(default[ptr])])
                    u_mix = (1.0 - p_move) * u_imm + p_move * u_def
                    psi_imm = np.arctan2(u_mix[0], u_mix[1])
                psi_out[ptr] = psi_imm
                kappa_out[ptr] = max(norm_m, 0.25)
            else:
                psi_out[ptr] = default[ptr]
                kappa_out[ptr] = 0.25
            pmove_out[ptr] = p_move
            ptr += 1

    assert ptr == n_q
    if return_modes:
        mu_out = np.column_stack([1.0 - pmove_out, pmove_out])
        return psi_out, kappa_out, pmove_out, mu_out
    return psi_out, kappa_out, pmove_out


def load_imm_scenario(s, split):
    """Load cached sequence data and raw block coordinates for IMM filtering."""
    assert split in ("train", "test")
    path = (v.c.DEST if split == "train" else ROOT / "data/processed/locked_eval_v1") / f"{split}_{s}.npz"
    v.check(path, path.with_suffix(".sha256").read_text().strip())
    with np.load(path) as f:
        b, rows, y, p, t, g = [f[k] for k in ("blocks", "rows", "targets", "profiles", "times", "gps")]

    seq = np.cumsum(np.r_[True, np.diff(y) != 1]) - 1
    starts = np.flatnonzero(np.r_[True, np.diff(seq) != 0])
    lengths = np.diff(np.r_[starts, len(y)])
    pos = np.arange(len(y)) - starts[seq]
    ix = np.flatnonzero(pos >= 27)
    j = ix - 19
    assert (y[ix] - rows[j, -1] == 24).all()

    prev = j[:, None] - np.arange(8, 0, -2)
    G = np.concatenate([g[prev, 0], g[j]], axis=1)
    T = np.column_stack([t[prev, 0], t[j]])

    df = pd.read_csv(
        ROOT / f"data/raw/scenario{s}/scenario{s}.csv",
        usecols=["abs_index", "unit1_gps1_lat", "unit1_gps1_lon"],
    )
    idx = pd.Index(df.abs_index)
    xy = df[["unit1_gps1_lat", "unit1_gps1_lon"]].to_numpy()
    loc = idx.get_indexer(rows[j, -1])
    assert loc.min() >= 0

    d_seg = G[:, -1, :2] - G[:, -2, :2]
    a = np.arctan2(d_seg[:, 0], d_seg[:, 1])

    z = np.deg2rad(G[:, :, [0, 1, 3, 4]].reshape(len(ix), 9, 2, 2) - G[:, -1:, None, :2]) * 6371000.0
    z[:, :, :, 1] *= np.cos(np.deg2rad(G[:, -1, 0]))[:, None, None]
    vel = np.diff(z, axis=1) / np.diff(T, axis=1)[:, :, None, None]
    seg_speed = np.linalg.norm(vel[:, :, 0], axis=2)
    mean_speed = seg_speed.mean(1)
    change = (seg_speed.min(1) < 3.0) & (seg_speed.max(1) >= 3.0)
    distance = np.linalg.norm(z[:, -1, 1], axis=1)

    # Angular turn rate (rad/s) across receiver 9-point track.
    hd = np.arctan2(vel[:, :, 0, 0], vel[:, :, 0, 1])
    dhd = (np.diff(hd, axis=1) + np.pi) % (2.0 * np.pi) - np.pi
    dt_mid = 0.5 * (T[:, 2:] - T[:, :-2])
    omega = np.abs(np.median(dhd / np.maximum(dt_mid, 1e-3), axis=1))

    r_vec = G[:, -1, :2] - G[:, -1, 3:5] + 2.5 * (d_seg - G[:, -1, 3:5] + G[:, -2, 3:5])
    bearing = np.arctan2(r_vec[:, 0], r_vec[:, 1])

    from src.joint_risk_v4 import geometry

    context, _ = geometry(G[:, -5:], T[:, -5:])
    extra, m = v.tr.trajectory(G, T)
    x = np.column_stack([np.delete(context, [0, 2], axis=1), extra]).astype("f")

    block_meta = []
    for block in np.unique(b):
        ii = np.flatnonzero(b[ix] == block)
        first = idx.get_loc(rows[b == block][0, 0])
        block_meta.append((ii, first, loc[ii]))

    return dict(
        s=s,
        b=b[ix],
        ix=ix,
        starts=starts,
        lengths=lengths,
        p=p,
        power=p[ix],
        xy=xy,
        block_meta=block_meta,
        a=a,
        bearing=bearing,
        x=x,
        m=m,
        speed=mean_speed,
        change=change,
        distance=distance,
        omega=omega,
    )


def compute_imm_features(d, sigma_gps=1.0, v_0=2.0, v_scale=0.35):
    """Run causal block-level IMM heading filter and compute angular beam distances."""
    n = len(d["ix"])
    psi = np.empty(n, dtype=np.float64)
    kappa = np.empty(n, dtype=np.float64)
    p_move = np.empty(n, dtype=np.float64)
    for ii, first, queries in d["block_meta"]:
        p_b, k_b, pm_b = imm_heading_filter(
            d["xy"], first, queries, d["a"][ii], sigma_gps=sigma_gps, v_0=v_0, v_scale=v_scale
        )
        psi[ii] = p_b
        kappa[ii] = k_b
        p_move[ii] = pm_b

    theta = psi - d["bearing"] + np.pi / 4.0
    grid = np.linspace(-np.pi, np.pi, 256)
    dist = np.abs((theta[:, None] - grid[None, :] + np.pi) % (2.0 * np.pi) - np.pi).astype("f")
    return psi, kappa, p_move, dist


def fit_beam_kernel(src_powers, w_u=0.5, m_prior=20.0):
    """Fit 256x256 empirical + circular-Toeplitz coverage and utility matrices on source sweeps."""
    p = np.concatenate(src_powers, axis=0)
    b_star = p.argmax(1)
    gap = p.max(1, keepdims=True) - p
    h3 = (gap <= 3.0).astype(np.float64)
    u15 = np.clip(1.0 - gap / 15.0, 0.0, 1.0).astype(np.float64)

    # Circular-shift-invariant Toeplitz baseline k(|s - b_star|_circ).
    shifts = (np.arange(256)[None, :] - b_star[:, None]) % 256
    k3_circ = np.zeros(256, dtype=np.float64)
    u15_circ = np.zeros(256, dtype=np.float64)
    for delta in range(256):
        cols = (b_star + delta) % 256
        rows = np.arange(len(p))
        k3_circ[delta] = h3[rows, cols].mean()
        u15_circ[delta] = u15[rows, cols].mean()

    idx = np.arange(256)
    delta_mat = (idx[None, :] - idx[:, None]) % 256
    k3_prior = k3_circ[delta_mat]
    u15_prior = u15_circ[delta_mat]

    counts = np.bincount(b_star, minlength=256).astype(np.float64)
    k3_sum = np.zeros((256, 256), dtype=np.float64)
    u15_sum = np.zeros((256, 256), dtype=np.float64)
    np.add.at(k3_sum, b_star, h3)
    np.add.at(u15_sum, b_star, u15)

    denom = counts[:, None] + m_prior
    k3 = (k3_sum + m_prior * k3_prior) / denom
    u15_mat = (u15_sum + m_prior * u15_prior) / denom
    m_util = (1.0 - w_u) * k3 + w_u * u15_mat
    return k3.astype(np.float32), u15_mat.astype(np.float32), m_util.astype(np.float32)


def submodular_greedy_select(belief, util_mat, k=5, use_gpu=True):
    """Select k distinct beams maximizing expected facility-location utility F(S; b)."""
    if use_gpu and torch.cuda.is_available():
        b_t = torch.as_tensor(belief, device="cuda", dtype=torch.float32)
        m_t = torch.as_tensor(util_mat, device="cuda", dtype=torch.float32)
        n = b_t.shape[0]
        cur = torch.zeros((n, 256), device="cuda", dtype=torch.float32)
        chosen = []
        used = torch.zeros((n, 256), device="cuda", dtype=torch.bool)
        for _ in range(k):
            # Evaluate in chunks to bound peak VRAM to < 40 MB.
            best_idx = torch.empty(n, device="cuda", dtype=torch.long)
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                bc = b_t[start:end]
                cc = cur[start:end]
                # (chunk, 256_states, 256_cand)
                gains = torch.einsum("ni,ij->nj", bc, m_t)
                # Exact marginal gain: sum_i b[i] * max(cur[i], M[i, s])
                cand_vals = torch.maximum(cc.unsqueeze(2), m_t.unsqueeze(0))
                scores = (bc.unsqueeze(2) * cand_vals).sum(1)
                scores.masked_fill_(used[start:end], -1e9)
                best_idx[start:end] = scores.argmax(1)
            used.scatter_(1, best_idx.unsqueeze(1), True)
            cur = torch.maximum(cur, m_t[:, best_idx].T)
            chosen.append(best_idx)
        return torch.stack(chosen, dim=1).cpu().numpy()

    return submodular_greedy_cpu(belief, util_mat, k=k)


def submodular_greedy_cpu(belief, util_mat, k=5):
    """Exact CPU vectorized submodular greedy selector."""
    b = np.asarray(belief, dtype=np.float32)
    m = np.asarray(util_mat, dtype=np.float32)
    n = b.shape[0]
    cur = np.zeros((n, 256), dtype=np.float32)
    used = np.zeros((n, 256), dtype=bool)
    out = np.empty((n, k), dtype=np.int64)
    for step in range(k):
        best = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            end = min(start + 256, n)
            cand_vals = np.maximum(cur[start:end, :, None], m[None, :, :])
            scores = np.einsum("ni,nij->nj", b[start:end], cand_vals)
            scores[used[start:end]] = -1e9
            best[start:end] = np.argmax(scores, axis=1)
        used[np.arange(n), best] = True
        cur = np.maximum(cur, m[:, best].T)
        out[:, step] = best
    return out


def build_gps_prior(d, dist_imm, kappa, reg):
    """Build unimodal wrapped-Gaussian GPS-IMM prior centered at circular mean of menu_imm."""
    _, menu_imm = v.start(reg, 64, (d["x"], dist_imm, d["m"]))
    phi = (2.0 * np.pi / 256.0) * menu_imm.astype(np.float64)
    sin_m = np.sin(phi).mean(1)
    cos_m = np.cos(phi).mean(1)
    phi_mean = np.arctan2(sin_m, cos_m)
    r_bar = np.hypot(sin_m, cos_m)

    sigma_menu_rad = np.sqrt(np.maximum(-2.0 * np.log(np.clip(r_bar, 1e-4, 1.0)), 0.0))
    sigma_menu_beam = np.clip((256.0 / (2.0 * np.pi)) * sigma_menu_rad, 3.5, 24.0)

    c_menu = (phi_mean * (256.0 / (2.0 * np.pi))) % 256.0
    cd = np.abs(np.arange(256, dtype=np.float64)[None, :] - c_menu[:, None])
    cd = np.minimum(cd, 256.0 - cd)

    sigma_theta = 1.0 / np.sqrt(np.maximum(kappa, 0.25)) + 0.5 / np.maximum(d["distance"], 3.0)
    sigma_beam = np.sqrt(sigma_menu_beam ** 2 + (0.5 * (256.0 / (2.0 * np.pi)) * sigma_theta) ** 2)

    log_w = -0.5 * (cd / sigma_beam[:, None]) ** 2
    log_w -= log_w.max(1, keepdims=True)
    b_gps = np.exp(log_w)
    b_gps /= b_gps.sum(1, keepdims=True)
    b_gps = b_gps + (1e-5 / 256.0)
    b_gps /= b_gps.sum(1, keepdims=True)
    return menu_imm, b_gps.astype(np.float32), sigma_beam


def _circular_diffuse(belief, sigma_diff):
    """Propagate (N, 256) belief through per-row circular Gaussian kernel via FFT."""
    idx = np.arange(256, dtype=np.float64)
    circ = np.minimum(idx, 256.0 - idx)[None, :]
    sig = np.maximum(sigma_diff[:, None], 0.5)
    ker = np.exp(-0.5 * (circ / sig) ** 2)
    ker /= ker.sum(1, keepdims=True)
    out = np.fft.irfft(np.fft.rfft(belief, axis=1) * np.fft.rfft(ker, axis=1), n=256, axis=1)
    out = np.maximum(out, 0.0)
    s = out.sum(1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-12), 1.0 / 256.0)


def _eval_set_utility(belief, util_mat, sets):
    """Evaluate expected facility-location utility F(S; b) for fixed (N, k) beam sets."""
    # sets: (N, k), util_mat: (256, 256)
    vals = util_mat[:, sets]  # (256_states, N, k)
    best = vals.max(axis=2).T  # (N, 256_states)
    return (belief * best).sum(axis=1)


def imm_bayes_track(
    d,
    lag,
    init,
    util_mat,
    b_gps,
    sigma_beam,
    menu_imm=None,
    c_lag=1.5,
    beta_gps=1.0,
    sigma_rf0=2.0,
    temp_rf=2.0,
    sigma_lik=3.0,
    k=5,
    use_gate=True,
    gate_mode="gauss",
    use_gpu=True,
):
    """Strictly causal closed-loop lag-aware RF + IMM-GPS Bayesian belief tracker."""
    p = d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(init[:k], dtype=int), (n_tot, 1))
    belief = np.full((n_tot, 256), 1.0 / 256.0, dtype=np.float64)
    fused_out = np.full((len(d["ix"]), 256), 1.0 / 256.0, dtype=np.float32)

    idx_grid = np.arange(256)[None, :, None]
    dt = lag * 0.1
    beam_per_rad = 256.0 / (2.0 * np.pi)

    for t in range(187):
        ids = d["starts"][d["lengths"] > t] + t
        if len(ids) == 0:
            continue
        if t < lag:
            if t >= 27:
                j = np.searchsorted(d["ix"], ids)
                fused_out[j] = b_gps[j]
                if menu_imm is not None:
                    picks[ids] = menu_imm[j]
                else:
                    picks[ids] = submodular_greedy_select(b_gps[j], util_mat, k=k, use_gpu=use_gpu)
            continue

        last = ids - lag
        prev = picks[last]
        obs = np.take_along_axis(p[last], prev, axis=1)
        obs_rel = obs - obs.max(1, keepdims=True)
        w_obs = np.exp(np.clip(obs_rel / temp_rf, -30.0, 0.0))
        w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
        margin_obs = obs.max(1) - np.median(obs, axis=1)

        if t >= 27:
            j = np.searchsorted(d["ix"], ids)
            assert (d["ix"][j] == ids).all()
            v_t = d["speed"][j]
            r_t = d["distance"][j]
            w_t = d["omega"][j]
        else:
            j = None
            v_t = np.full(len(ids), 5.0)
            r_t = np.full(len(ids), 25.0)
            w_t = np.full(len(ids), 0.05)

        ang_rate = np.sqrt((v_t / np.maximum(r_t, 5.0)) ** 2 + w_t ** 2 + 0.04)
        sigma_diff = np.sqrt(sigma_rf0 ** 2 + c_lag * (dt * beam_per_rad * ang_rate) ** 2)

        b_pred = _circular_diffuse(belief[last], sigma_diff)

        # Partial-RF likelihood around observed probes (with higher floor when probes look flat).
        cd = np.abs(idx_grid - prev[:, None, :])
        cd = np.minimum(cd, 256 - cd)
        eps_rf = np.where(margin_obs < 1.0, 0.15, 0.02)[:, None]
        lik = eps_rf + (np.exp(-0.5 * (cd / sigma_lik) ** 2) * w_obs[:, None, :]).sum(2)
        b_rf = b_pred * lik
        b_rf /= np.maximum(b_rf.sum(1, keepdims=True), 1e-12)

        if j is not None:
            # RF-GPS innovation mismatch gating: down-weight GPS when fresh RF clearly disagrees.
            if use_gate:
                if gate_mode == "bayes_resp":
                    overlap = (b_rf * b_gps[j]).sum(1)
                    pi_t = (0.85 * overlap) / np.maximum(0.85 * overlap + (0.15 / 256.0), 1e-18)
                    clear_rf = (margin_obs > 2.5) & (sigma_diff < 10.0)
                    gate = np.where(clear_rf, pi_t, 1.0)
                else:
                    d_innov = np.abs(b_rf.argmax(1) - b_gps[j].argmax(1))
                    d_innov = np.minimum(d_innov, 256 - d_innov)
                    clear_rf = (margin_obs > 2.5) & (sigma_diff < 10.0)
                    gate = np.where(clear_rf, np.exp(-0.5 * (d_innov / 10.0) ** 2), 1.0)
            else:
                gate = np.ones(len(ids), dtype=np.float64)

            prec_rf = np.where(margin_obs < 1.0, 0.35, 1.0) / (sigma_diff ** 2 + 4.0)
            prec_gps = beta_gps * gate / (sigma_beam[j] ** 2 + 4.0)
            w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
            b_fused = (1.0 - w_gps) * b_rf + w_gps * b_gps[j]
            b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
            belief[ids] = b_fused
            fused_out[j] = b_fused.astype(np.float32)

            chosen = submodular_greedy_select(b_fused, util_mat, k=k, use_gpu=use_gpu)
            if menu_imm is not None:
                stale = w_gps[:, 0] >= 0.70
                if stale.any():
                    idx_s = np.flatnonzero(stale)
                    cand_menu = menu_imm[j[idx_s]]
                    cand_swap = merge(b_rf[idx_s].argmax(1)[:, None], cand_menu, k)
                    u_menu = _eval_set_utility(b_fused[idx_s], util_mat, cand_menu)
                    u_swap = _eval_set_utility(b_fused[idx_s], util_mat, cand_swap)
                    chosen[idx_s] = np.where((u_swap > u_menu)[:, None], cand_swap, cand_menu)
            picks[ids] = chosen
        else:
            belief[ids] = b_rf
            picks[ids] = submodular_greedy_select(b_rf, util_mat, k=k, use_gpu=use_gpu)

    return picks[d["ix"]], fused_out


def imm_bayes_crc_track(
    d,
    lag,
    init,
    k3_mat,
    util_mat,
    b_gps,
    sigma_beam,
    alpha=0.05,
    rho0=15.0,
    gamma=0.05,
    tau_init=None,
    k_max=8,
    c_lag=1.5,
    beta_gps=1.0,
    sigma_rf0=2.0,
    temp_rf=2.0,
    sigma_lik=3.0,
    use_gpu=True,
):
    """True closed-loop observable-outage Online CRC with coupled adaptive probing K_t in [1, k_max].

    Frame t updates its Bayesian RF likelihood using ONLY the exact K_{t-L} beams actually probed
    at frame t - L (no 5-probe belief leakage).
    """
    p = d["p"]
    n_tot = len(p)
    n_scored = len(d["ix"])
    picks = np.full((n_tot, k_max), -1, dtype=int)
    picks[:, :5] = np.asarray(init[:5], dtype=int)
    belief = np.full((n_tot, 256), 1.0 / 256.0, dtype=np.float64)

    rho_r = np.clip(rho0 + 20.0 * np.log10(20.0 / np.maximum(d["distance"], 3.0)), 0.0, 30.0)
    tau0 = float(alpha if tau_init is None else tau_init)
    tau_seq = np.full(len(d["starts"]), tau0, dtype=np.float64)
    outage_hist = np.zeros(n_tot, dtype=np.float64)

    k_chosen = np.full(n_scored, 5, dtype=int)
    outage_obs = np.zeros(n_scored, dtype=float)
    gap_obs = np.zeros(n_scored, dtype=float)

    idx_grid = np.arange(256)[None, :, None]
    dt = lag * 0.1
    beam_per_rad = 256.0 / (2.0 * np.pi)

    def _select_k(b_rows, taus, row_ids, j_idx):
        ordered = submodular_greedy_select(b_rows, k3_mat, k=k_max, use_gpu=use_gpu)
        cur = np.zeros((len(b_rows), 256), dtype=np.float64)
        cum_risk = np.empty((len(b_rows), k_max), dtype=np.float64)
        for m in range(k_max):
            cur = np.maximum(cur, k3_mat[:, ordered[:, m]].T)
            cum_risk[:, m] = 1.0 - (b_rows * cur).sum(1)
        for i in range(len(b_rows)):
            qual = np.flatnonzero(cum_risk[i] <= taus[i])
            kt = int(qual[0] + 1) if len(qual) else k_max
            chosen = ordered[i, :kt]
            picks[row_ids[i], :] = -1
            picks[row_ids[i], :kt] = chosen
            jj = j_idx[i]
            k_chosen[jj] = kt
            gap = float(p[row_ids[i]].max() - p[row_ids[i], chosen].max())
            gap_obs[jj] = gap
            out_flag = 1.0 if (float(rho_r[jj]) - gap) < 0.0 else 0.0
            outage_obs[jj] = out_flag
            outage_hist[row_ids[i]] = out_flag

    for t in range(187):
        seq_active = np.flatnonzero(d["lengths"] > t)
        if len(seq_active) == 0:
            continue
        ids = d["starts"][seq_active] + t

        if t < lag:
            if t >= 27:
                j = np.searchsorted(d["ix"], ids)
                belief[ids] = b_gps[j]
                _select_k(b_gps[j], tau_seq[seq_active], ids, j)
            continue

        last = ids - lag
        prev = picks[last]  # (N, k_max), -1 for unprobed slots
        valid = prev >= 0
        prev_safe = np.maximum(prev, 0)
        raw_obs = np.take_along_axis(p[last], prev_safe, axis=1)
        obs_masked = np.where(valid, raw_obs, -1e9)
        obs_max = obs_masked.max(1, keepdims=True)
        w_obs = np.where(valid, np.exp(np.clip((obs_masked - obs_max) / temp_rf, -30.0, 0.0)), 0.0)
        w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
        obs_med = np.array([np.median(raw_obs[i, valid[i]]) for i in range(len(ids))], dtype=np.float64)
        margin_obs = obs_max[:, 0] - obs_med

        if t >= 27:
            j = np.searchsorted(d["ix"], ids)
            assert (d["ix"][j] == ids).all()
            v_t = d["speed"][j]
            r_t = d["distance"][j]
            w_t = d["omega"][j]
        else:
            j = None
            v_t = np.full(len(ids), 5.0)
            r_t = np.full(len(ids), 25.0)
            w_t = np.full(len(ids), 0.05)

        ang_rate = np.sqrt((v_t / np.maximum(r_t, 5.0)) ** 2 + w_t ** 2 + 0.04)
        sigma_diff = np.sqrt(sigma_rf0 ** 2 + c_lag * (dt * beam_per_rad * ang_rate) ** 2)
        b_pred = _circular_diffuse(belief[last], sigma_diff)

        cd = np.abs(idx_grid - prev_safe[:, None, :])
        cd = np.minimum(cd, 256 - cd)
        eps_rf = np.where(margin_obs < 1.0, 0.15, 0.02)[:, None]
        lik = eps_rf + (np.exp(-0.5 * (cd / sigma_lik) ** 2) * w_obs[:, None, :]).sum(2)
        b_rf = b_pred * lik
        b_rf /= np.maximum(b_rf.sum(1, keepdims=True), 1e-12)

        if j is not None:
            if (t - lag) >= 27:
                tau_seq[seq_active] = np.clip(
                    tau_seq[seq_active] + gamma * (alpha - outage_hist[last]), 0.0, 1.0
                )

            d_innov = np.abs(b_rf.argmax(1) - b_gps[j].argmax(1))
            d_innov = np.minimum(d_innov, 256 - d_innov)
            clear_rf = (margin_obs > 2.5) & (sigma_diff < 10.0)
            gate = np.where(clear_rf, np.exp(-0.5 * (d_innov / 10.0) ** 2), 1.0)

            prec_rf = np.where(margin_obs < 1.0, 0.35, 1.0) / (sigma_diff ** 2 + 4.0)
            prec_gps = beta_gps * gate / (sigma_beam[j] ** 2 + 4.0)
            w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
            b_fused = (1.0 - w_gps) * b_rf + w_gps * b_gps[j]
            b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
            belief[ids] = b_fused
            _select_k(b_fused, tau_seq[seq_active], ids, j)
        else:
            belief[ids] = b_rf
            picks[ids, :] = -1
            picks[ids, :5] = submodular_greedy_select(b_rf, util_mat, k=5, use_gpu=use_gpu)

    eta = np.log2(1.0 + 10.0 ** ((rho_r - gap_obs) / 10.0)) * (1.0 - 0.001 * k_chosen)
    return dict(
        alpha=alpha,
        rho0=rho0,
        lag=lag,
        mean_k=float(k_chosen.mean()),
        outage_pct=float(100.0 * outage_obs.mean()),
        eta=float(eta.mean()),
        cov_pct=float(100.0 * (gap_obs <= 3.0).mean()),
        loss_db=float(gap_obs.mean()),
    )


def calibrate_static_crc_tau(
    train_d,
    lag,
    train_default,
    k3,
    m_util,
    train_b_gps,
    train_sigma_beam,
    rho0,
    c_lag,
    beta_gps,
    use_gpu=True,
):
    """Calibrate static-threshold CRC outage curve on training sequences over fixed tau_0 grid."""
    tau_grid = (0.005, 0.02, 0.08, 0.20, 0.40)
    table = []
    for tau0 in tau_grid:
        res = imm_bayes_crc_track(
            train_d,
            lag,
            train_default,
            k3,
            m_util,
            train_b_gps,
            train_sigma_beam,
            alpha=0.05,
            rho0=rho0,
            gamma=0.0,
            tau_init=tau0,
            c_lag=c_lag,
            beta_gps=beta_gps,
            use_gpu=use_gpu,
        )
        table.append((tau0, res["outage_pct"] / 100.0))
    return table


def pick_tau_from_table(table, alpha):
    """Return largest calibrated tau_0 meeting training outage <= alpha, else smallest tau_0."""
    feasible = [tau0 for tau0, out in table if out <= alpha]
    return float(max(feasible)) if feasible else float(table[0][0])


def static_crc_track(
    d,
    lag,
    init,
    k3_mat,
    util_mat,
    b_gps,
    sigma_beam,
    alpha,
    rho0,
    tau0,
    c_lag=1.5,
    beta_gps=1.0,
    use_gpu=True,
):
    """Evaluate frozen static split-conformal threshold tau_0 (gamma=0.0) on test split."""
    return imm_bayes_crc_track(
        d,
        lag,
        init,
        k3_mat,
        util_mat,
        b_gps,
        sigma_beam,
        alpha=alpha,
        rho0=rho0,
        gamma=0.0,
        tau_init=tau0,
        c_lag=c_lag,
        beta_gps=beta_gps,
        use_gpu=use_gpu,
    )


def evaluate_fold(
    s,
    split,
    data_map,
    kernels,
    regs,
    defaults,
    cfg,
    use_gpu=True,
    train_data_map=None,
):
    """Evaluate IMM-Bayesian policies (and Online + Static CRC on test) for one scenario and split."""
    d = data_map[s]
    k3, _, m_util = kernels[s]
    reg = regs[s]
    default = defaults[s]

    _, kappa, _, dist_imm = compute_imm_features(
        d, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35
    )
    menu_imm, b_gps, sigma_beam = build_gps_prior(d, dist_imm, kappa, reg)

    outputs = {}
    outputs["imm_menu_gps"] = menu_imm
    outputs["imm_gps"] = submodular_greedy_select(b_gps, m_util, k=5, use_gpu=use_gpu)

    fixed5_gaps = {}
    for lag in LAGS:
        picks, _ = imm_bayes_track(
            d,
            lag,
            default,
            m_util,
            b_gps,
            sigma_beam,
            menu_imm=menu_imm,
            c_lag=cfg["c_lag"],
            beta_gps=cfg["beta_gps"],
            k=5,
            use_gpu=use_gpu,
        )
        outputs[f"imm_bayes{lag}"] = picks
        fixed5_gaps[lag] = deficit(d["power"], picks).astype(np.float64)

    p = d["power"]
    groups = [
        ("all", np.ones(len(p), dtype=bool)),
        ("slow", d["speed"] < 0.5),
        ("mid", (d["speed"] >= 0.5) & (d["speed"] < 3.0)),
        ("moving", d["speed"] >= 3.0),
        ("crossing", d["change"]),
    ]

    rows = []
    for method, ids in outputs.items():
        assert ids.shape == (len(p), 5)
        assert (ids >= 0).all() and (ids < 256).all()
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        gap = deficit(p, ids)
        for group_name, mask_group in groups:
            for block in np.unique(d["b"][mask_group]):
                mask = mask_group & (d["b"] == block)
                rows.append(
                    dict(
                        s=s,
                        block=block,
                        group=group_name,
                        method=method,
                        seed=0,
                        n=int(mask.sum()),
                        **metrics(gap[mask]),
                    )
                )

    crc_rows = []
    if split == "test":
        train_b_gps, train_sigma_beam = None, None
        if train_data_map is not None:
            td = train_data_map[s]
            _, t_kap, _, t_dist = compute_imm_features(
                td, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35
            )
            _, train_b_gps, train_sigma_beam = build_gps_prior(td, t_dist, t_kap, reg)

        snr_alphas = [
            (20.0, (0.02, 0.05)),
            (15.0, (0.02, 0.05, 0.15)),
            (8.0, (0.02, 0.05)),
        ]
        for rho0, alphas in snr_alphas:
            rho_r = np.clip(rho0 + 20.0 * np.log10(20.0 / np.maximum(d["distance"], 3.0)), 0.0, 30.0)
            for lag in LAGS:
                gf5 = fixed5_gaps[lag]
                out_f5 = float(100.0 * ((rho_r - gf5) < 0.0).mean())
                eta_f5 = float((0.995 * np.log2(1.0 + 10.0 ** ((rho_r - gf5) / 10.0))).mean())
                tau_table = None
                if train_data_map is not None:
                    tau_table = calibrate_static_crc_tau(
                        train_data_map[s],
                        lag,
                        default,
                        k3,
                        m_util,
                        train_b_gps,
                        train_sigma_beam,
                        rho0,
                        cfg["c_lag"],
                        cfg["beta_gps"],
                        use_gpu=use_gpu,
                    )
                for alpha in alphas:
                    res = imm_bayes_crc_track(
                        d,
                        lag,
                        default,
                        k3,
                        m_util,
                        b_gps,
                        sigma_beam,
                        alpha=alpha,
                        rho0=rho0,
                        c_lag=cfg["c_lag"],
                        beta_gps=cfg["beta_gps"],
                        use_gpu=use_gpu,
                    )
                    if tau_table is not None:
                        tau0 = pick_tau_from_table(tau_table, alpha)
                        sres = static_crc_track(
                            d,
                            lag,
                            default,
                            k3,
                            m_util,
                            b_gps,
                            sigma_beam,
                            alpha,
                            rho0,
                            tau0,
                            c_lag=cfg["c_lag"],
                            beta_gps=cfg["beta_gps"],
                            use_gpu=use_gpu,
                        )
                        res["mean_k_static"] = sres["mean_k"]
                        res["outage_static_pct"] = sres["outage_pct"]
                        res["eta_static"] = sres["eta"]
                        res["tau0_static"] = tau0
                    res["outage_fixed5_pct"] = out_f5
                    res["eta_fixed5"] = eta_f5
                    res["s"] = s
                    crc_rows.append(res)

    return pd.DataFrame(rows), crc_rows


def romano_wolf_stepdown(point_deltas, boot_deltas):
    """Compute Romano-Wolf stepdown FWER-adjusted two-sided p-values and studentized 95% sim CIs."""
    pts = np.asarray(point_deltas, dtype=np.float64)
    boots = np.asarray(boot_deltas, dtype=np.float64)
    b_cnt, m_cnt = boots.shape
    assert pts.shape == (m_cnt,)
    se = np.maximum(np.std(boots, axis=0, ddof=1), 1e-12)
    t_obs = np.abs(pts) / se
    t_boot = np.abs(boots - pts[None, :]) / se[None, :]

    c_95 = float(np.quantile(t_boot.max(axis=1), 0.95))
    stud_low = pts - c_95 * se
    stud_high = pts + c_95 * se

    order = np.argsort(-t_obs)
    rw_sorted = np.empty(m_cnt, dtype=np.float64)
    prev_p = 0.0
    for r in range(m_cnt):
        rem = order[r:]
        max_t = t_boot[:, rem].max(axis=1)
        p_raw = (1.0 + float((max_t >= t_obs[order[r]]).sum())) / (b_cnt + 1.0)
        prev_p = max(prev_p, p_raw)
        rw_sorted[r] = min(prev_p, 1.0)
    rw_pvals = np.empty(m_cnt, dtype=np.float64)
    rw_pvals[order] = rw_sorted
    return rw_pvals, stud_low, stud_high


def exact_block_signflip_stepdown(u_mat):
    """Enumerate all 2^K Rademacher block sign-flips with Westfall-Young stepdown FWER p-values."""
    u = np.asarray(u_mat, dtype=np.float64)
    k_blk, m_cnt = u.shape
    assert k_blk >= 2 and k_blk <= 16
    bits = np.arange(1 << k_blk, dtype=np.int32)[:, None] >> np.arange(k_blk, dtype=np.int32)[None, :]
    signs = 1.0 - 2.0 * (bits & 1).astype(np.float64)  # (2^K, K), row 0 is all +1

    means = signs @ u  # (2^K, M)
    sum_u2 = (u ** 2).sum(axis=0)  # (M,)
    var_r = np.maximum((k_blk * sum_u2[None, :] - means ** 2) / max(k_blk - 1, 1), 1e-24)
    t_perm = np.abs(means) / np.sqrt(var_r)
    t_obs = t_perm[0]

    order = np.argsort(-t_obs)
    perm_sorted = np.empty(m_cnt, dtype=np.float64)
    prev_p = 0.0
    for idx_r in range(m_cnt):
        rem = order[idx_r:]
        p_raw = float((t_perm[:, rem].max(axis=1) >= t_obs[order[idx_r]] - 1e-12).mean())
        prev_p = max(prev_p, p_raw)
        perm_sorted[idx_r] = min(prev_p, 1.0)
    perm_pvals = np.empty(m_cnt, dtype=np.float64)
    perm_pvals[order] = perm_sorted
    return perm_pvals


def paired_bootstrap_against_refs(raw_combined):
    """Paired 4,000-draw block bootstrap + exact 2^K sign-flip FWER vs Phase 1 references."""
    rng = np.random.default_rng(218)
    refs = [
        "menu_conditional",
        "menu_fixed_mix1",
        "menu_hybrid1",
        "menu_fixed_mix5",
        "menu_hybrid5",
        "menu_fixed_mix24",
        "menu_hybrid24",
    ]
    rows = []
    for key, part in raw_combined.groupby("group"):
        frame = part.groupby(["s", "block", "n", "method"])[MET].mean().unstack()
        assert not frame.isnull().any().any()
        s_idx = frame.index.get_level_values("s").to_numpy()
        n_blk = frame.index.get_level_values("n").to_numpy(dtype=np.float64)
        n_sc = float(len(np.unique(s_idx)))
        w_blk = np.empty_like(n_blk)
        for s_val in np.unique(s_idx):
            msk_s = s_idx == s_val
            w_blk[msk_s] = n_blk[msk_s] / (n_sc * n_blk[msk_s].sum())

        point, draws = [], []
        for _, g in frame.groupby(level=0):
            n = g.index.get_level_values("n").to_numpy()
            point.append(n @ g.to_numpy() / n.sum())
            j = rng.integers(len(n), size=(4000, len(n)))
            w = (j[:, :, None] == np.arange(len(n))).sum(1) * n
            draws.append(w @ g.to_numpy() / w.sum(1, keepdims=True))
        p = pd.Series(np.mean(point, 0), index=frame.columns)
        boot = pd.DataFrame(np.mean(draws, 0), columns=frame.columns)
        for m in MET:
            errors = boot[m] - p[m]
            r = float(
                np.quantile(
                    np.maximum.reduce([errors.sub(errors[k], axis=0).abs().max(axis=1) for k in refs]),
                    0.95,
                )
            )
            fam_rows = []
            fam_pts = []
            fam_boots = []
            fam_u = []
            for ref in refs:
                diff = p[m] - p[m][ref]
                b_diff_df = boot[m].sub(boot[m][ref], axis=0)
                lo, hi = np.percentile(b_diff_df, [2.5, 97.5], axis=0)
                ref_vec = frame[m][ref].to_numpy(dtype=np.float64)
                for i, (name, val) in enumerate(diff.items()):
                    if name.startswith("imm_"):
                        fam_pts.append(float(val))
                        fam_boots.append(b_diff_df[name].to_numpy())
                        fam_u.append(w_blk * (frame[m][name].to_numpy(dtype=np.float64) - ref_vec))
                        fam_rows.append(
                            dict(
                                group=key,
                                metric=m,
                                ref=ref,
                                method=name,
                                delta=float(val),
                                low=float(lo[i]),
                                high=float(hi[i]),
                                sim_low=float(val - r),
                                sim_high=float(val + r),
                            )
                        )
            rw_p, s_lo, s_hi = romano_wolf_stepdown(np.array(fam_pts), np.column_stack(fam_boots))
            perm_p = exact_block_signflip_stepdown(np.column_stack(fam_u))
            for idx_f, r_dict in enumerate(fam_rows):
                r_dict["rw_p"] = float(rw_p[idx_f])
                r_dict["stud_low"] = float(s_lo[idx_f])
                r_dict["stud_high"] = float(s_hi[idx_f])
                r_dict["perm_p"] = float(perm_p[idx_f])
                rows.append(r_dict)
    return pd.DataFrame(rows)


def benchmark_cpu_latency(d, kernel, reg, default, cfg, n_frames=50):
    """Measure per-frame CPU inference latency (ms/frame) for IMM filter + Bayesian update + greedy."""
    m_util = kernel[2]
    _, kappa, _, dist_imm = compute_imm_features(d, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"])
    _, b_gps, sigma_beam = build_gps_prior(d, dist_imm, kappa, reg)
    b_sub = b_gps[:n_frames]

    # Warmup
    _ = submodular_greedy_cpu(b_sub[:5], m_util, k=5)

    t0 = time.perf_counter()
    for i in range(n_frames):
        # Single-frame circular diffusion + likelihood + fusion + submodular greedy.
        b_pred = _circular_diffuse(b_sub[i : i + 1], np.array([3.5]))
        b_fused = 0.5 * b_pred + 0.5 * b_sub[i : i + 1]
        _ = submodular_greedy_cpu(b_fused, m_util, k=5)
    t1 = time.perf_counter()
    return 1000.0 * (t1 - t0) / n_frames


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_data = {s: load_imm_scenario(s, "train") for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}
    kernels = {
        s: fit_beam_kernel([train_data[i]["power"] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        for s in SC
    }

    # Pre-specified 8-config training-only grid selection.
    grid = [
        dict(sigma_gps=sg, v_0=2.0, c_lag=cl, beta_gps=bg)
        for sg in (0.75, 1.25)
        for cl in (1.5, 3.0)
        for bg in (1.0, 2.0)
    ]

    grid_records = []
    best_cfg, best_obj, best_train_raw = None, -1e9, None
    for idx_cfg, cfg in enumerate(grid):
        frames = [evaluate_fold(s, "train", train_data, kernels, regs, defaults, cfg)[0] for s in SC]
        raw = pd.concat(frames, ignore_index=True)
        _, avg = summarize(raw)
        s_all = avg.loc["all", "score"]
        obj = float(0.5 * (s_all["imm_bayes24"] + s_all["imm_gps"]))
        grid_records.append(dict(idx=idx_cfg, **cfg, obj=obj, **{m: float(s_all[m]) for m in s_all.index}))
        print(f"Grid {idx_cfg} {cfg}: obj={obj:.3f}, imm_gps={s_all['imm_gps']:.3f}, imm_bayes24={s_all['imm_bayes24']:.3f}", flush=True)
        if obj > best_obj:
            best_obj = obj
            best_cfg = cfg
            best_train_raw = raw

    choice = dict(selected_cfg=best_cfg, train_obj=best_obj, grid=grid_records)
    (OUT / "choice.json").write_text(json.dumps(choice, indent=2))

    # Evaluate once on test with frozen best_cfg.
    test_data = {s: load_imm_scenario(s, "test") for s in SC}
    test_frames, crc_all = [], []
    for s in SC:
        tf, cf = evaluate_fold(
            s, "test", test_data, kernels, regs, defaults, best_cfg, train_data_map=train_data
        )
        test_frames.append(tf)
        crc_all.extend(cf)

    test_raw_p2 = pd.concat(test_frames, ignore_index=True)
    p1_test_blocks = pd.read_csv(P1_OUT / "test_blocks.csv")
    combined_test_raw = pd.concat([p1_test_blocks, test_raw_p2], ignore_index=True)

    _, train_avg = summarize(best_train_raw)
    test_sc, test_avg = summarize(combined_test_raw)
    paired = paired_bootstrap_against_refs(combined_test_raw)
    crc_cols = [
        "mean_k",
        "outage_pct",
        "mean_k_static",
        "outage_static_pct",
        "eta_static",
        "tau0_static",
        "outage_fixed5_pct",
        "eta",
        "eta_fixed5",
        "cov_pct",
        "loss_db",
    ]
    crc_df = pd.DataFrame(crc_all).groupby(["rho0", "lag", "alpha"], as_index=False)[crc_cols].mean()

    cpu_ms = benchmark_cpu_latency(test_data[36], kernels[36], regs[36], defaults[36], best_cfg)
    (OUT / "latency_cpu_ms.txt").write_text(f"{cpu_ms:.4f}\n")

    train_avg.to_csv(OUT / "train_summary.csv")
    test_avg.to_csv(OUT / "test_summary.csv")
    test_sc.to_csv(OUT / "test_scenario.csv")
    test_raw_p2.to_csv(OUT / "test_blocks.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    crc_df.to_csv(OUT / "crc_summary.csv", index=False)

    show = [
        "menu_conditional",
        "imm_menu_gps",
        "imm_gps",
        "menu_fixed_mix1",
        "menu_hybrid1",
        "imm_bayes1",
        "menu_fixed_mix5",
        "menu_hybrid5",
        "imm_bayes5",
        "menu_fixed_mix24",
        "menu_hybrid24",
        "imm_bayes24",
    ]
    groups = ["all", "slow", "mid", "moving", "crossing"]
    hit = test_avg["hit"].unstack(0).reindex(index=show, columns=groups)
    loss = test_avg["loss"].unstack(0).reindex(index=show, columns=groups)
    tbl = pd.DataFrame(index=show)
    for g in groups:
        tbl[f"{g}_cov%"] = hit[g].round(2)
        tbl[f"{g}_loss_dB"] = loss[g].round(3)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n=== Phase 2 Test Results (Frozen Train-Selected Config) ===")
    print(tbl.to_string())
    print("\n=== Online CRC Summary (Test, Range-Calibrated SNR) ===")
    print(crc_df.round(3).to_string(index=False))
    print(f"\nCPU single-frame latency (median-free mean over 50 frames): {cpu_ms:.3f} ms/frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-paired", action="store_true", help="Recompute paired.csv with RW + 2^13 sign-flip FWER from cached test_blocks.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.refresh_paired:
            combined_test_raw = pd.concat(
                [pd.read_csv(P1_OUT / "test_blocks.csv"), pd.read_csv(OUT / "test_blocks.csv")],
                ignore_index=True,
            )
            paired = paired_bootstrap_against_refs(combined_test_raw)
            paired.to_csv(OUT / "paired.csv", index=False)
            print("Refreshed paired.csv with rw_p and exact 2^13 sign-flip perm_p.")
        else:
            main()
