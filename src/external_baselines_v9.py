"""External competitive baselines on DeepSense-V2V under the identical delayed K=5 protocol.

Evaluates three independent paradigms strictly on the locked 46,720 train / 16,796 test
windows across feedback lags L in {1, 5, 24} with zero unprobed-beam leakage:
  1. gru_rf_gps{1,5,24}  - PyTorch CUDA 2-layer causal GRU beam predictor (source-trained LOSO).
  2. ekf_rf_gps{1,5,24}  - Standard 2-state circular EKF beam-angle + rate tracker.
  3. ucb_bandit{1,5,24}  - Discounted GPS-contextual UCB beam-selection bandit.
"""
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC
from src.imm_bayes_v9 import (
    LAGS,
    MET,
    OUT,
    _circular_diffuse,
    _eval_set_utility,
    build_geometric_gps_prior,
    build_gps_prior,
    compute_imm_features,
    exact_block_signflip_stepdown,
    fit_beam_kernel,
    imm_bayes_track,
    load_imm_scenario,
    romano_wolf_stepdown,
    submodular_greedy_cpu,
)
from src.phase1_baselines_v9 import OUT as P1_OUT, track_v9
from src.feedback_v8 import load as load_v8
from src.replay_v8 import merge, metrics, summarize
from src.review_replay import deficit

_BEAM_ANG = np.linspace(-np.pi, np.pi, 256, endpoint=False)
_BEAM_SIN = np.sin(_BEAM_ANG)
_BEAM_COS = np.cos(_BEAM_ANG)
_IDX = np.arange(256)
_CD_GEO = np.minimum(np.abs(_IDX[:, None] - _IDX[None, :]), 256 - np.abs(_IDX[:, None] - _IDX[None, :]))
_K_GEO = np.exp(-0.5 * (_CD_GEO / 2.0) ** 2).astype(np.float32)


def _wrap_angle(ang):
    return (ang + np.pi) % (2.0 * np.pi) - np.pi


def _prepare_sequences(d, kappa, dist_imm):
    """Build sequence-aligned arrays over raw trajectories (1..lengths[q]-1)."""
    n_tot = len(d["p"])
    n_seq = len(d["starts"])
    max_len = int(d["lengths"].max())

    # Map every row idx in d['ix'] back to (seq_id, pos_in_seq) and global kinematic features.
    theta_gps_rel = _wrap_angle(d["bearing"] - d["a"] - np.pi / 4.0)  # unused directly; use exact prior centroid
    # Exact circular mean angle of (theta grid) where b_gps peaks:
    theta_beam_gps = _wrap_angle(
        np.arctan2(-dist_imm[:, :, 0] if False else 0.0, 1.0)
    )
    return n_tot, n_seq, max_len


def _gps_center_and_spread(d, dist_imm, kappa, reg):
    _, b_gps, sigma_beam = build_gps_prior(d, dist_imm, kappa, reg)
    cs = (b_gps @ _BEAM_SIN)
    cc = (b_gps @ _BEAM_COS)
    theta_gps = np.arctan2(cs, cc)
    return b_gps, sigma_beam, theta_gps


def run_ekf_tracker(d, lag, init, theta_gps, kappa_gps, sigma_beam):
    """Standard 2-state circular EKF tracking beam azimuth theta and rate omega."""
    p = d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(init[:5], dtype=int), (n_tot, 1))

    # Build lookup from global frame index -> index in d['ix']
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[d["ix"]] = np.arange(len(d["ix"]))

    for s_idx in range(len(d["starts"])):
        st = int(d["starts"][s_idx])
        ln = int(d["lengths"][s_idx])

        # Initialize EKF at first valid delayed GPS row if available, else beam 0
        j0 = ix_map[min(st + 27, st + ln - 1)]
        theta = float(theta_gps[j0]) if j0 >= 0 else 0.0
        omega = 0.0
        P = np.diag([0.15, 0.20])

        for t in range(ln):
            gid = st + t
            dt_step = 0.1
            theta = float(_wrap_angle(theta + omega * dt_step))
            F_mat = np.array([[1.0, dt_step], [0.0, 1.0]])
            j = ix_map[gid]
            spd = float(d["speed"][j]) if j >= 0 else 5.0
            dist = float(d["distance"][j]) if j >= 0 else 25.0
            q_ang = (0.04 + 0.10 * (spd / max(dist, 5.0)) ** 2) * (dt_step ** 2)
            Q = np.diag([max(q_ang, 0.0025), 0.04])
            P = F_mat @ P @ F_mat.T + Q

            if j >= 0:
                innov_g = float(_wrap_angle(theta_gps[j] - theta))
                r_gps = 1.0 / max(float(kappa_gps[j]), 0.5) + (0.75 / max(dist, 3.0)) ** 2 + 0.04
                s_cov = P[0, 0] + r_gps
                k_gain = P[:, 0] / s_cov
                theta = float(_wrap_angle(theta + k_gain[0] * innov_g))
                omega = float(np.clip(omega + k_gain[1] * innov_g, -2.5, 2.5))
                P = (np.eye(2) - np.outer(k_gain, np.array([1.0, 0.0]))) @ P

            if t >= lag:
                last = gid - lag
                prev = picks[last]
                obs = p[last, prev]
                obs_max = obs.max()
                w = np.exp(np.clip((obs - obs_max) / 2.0, -30.0, 0.0))
                w /= max(w.sum(), 1e-12)
                theta_rf = float(np.arctan2(np.sum(w * _BEAM_SIN[prev]), np.sum(w * _BEAM_COS[prev])))
                margin = float(obs_max - np.median(obs))
                r_rf = (0.015 + 0.012 * lag) if margin >= 1.0 else 1.25
                innov_r = float(_wrap_angle(theta_rf - theta))
                s_cov = P[0, 0] + r_rf
                k_gain = P[:, 0] / s_cov
                theta = float(_wrap_angle(theta + k_gain[0] * innov_r))
                omega = float(np.clip(omega + k_gain[1] * innov_r, -2.5, 2.5))
                P = (np.eye(2) - np.outer(k_gain, np.array([1.0, 0.0]))) @ P

            if t >= 27:
                c_beam = int(np.round((theta + np.pi) / (2.0 * np.pi) * 256.0)) % 256
                sig_b = np.sqrt(max(P[0, 0], 1e-4)) * (256.0 / (2.0 * np.pi))
                step = int(np.clip(np.round(0.75 * sig_b), 1, 7))
                offs = np.array([-2 * step, -step, 0, step, 2 * step], dtype=int)
                cand = (c_beam + offs) % 256
                # Guarantee 5 unique sorted beams
                if len(np.unique(cand)) < 5:
                    cand = (c_beam + np.array([-2, -1, 0, 1, 2])) % 256
                picks[gid] = np.sort(cand)

    return picks[d["ix"]]


def run_ucb_bandit(d, lag, init, b_gps):
    """Discounted contextual UCB beam-selection bandit over 256 arms using only observed probes."""
    p = d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(init[:5], dtype=int), (n_tot, 1))

    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[d["ix"]] = np.arange(len(d["ix"]))

    gamma_b = 0.88 if lag == 1 else (0.82 if lag == 5 else 0.72)
    c_ucb = 0.35
    w_prior = 0.85

    for s_idx in range(len(d["starts"])):
        st = int(d["starts"][s_idx])
        ln = int(d["lengths"][s_idx])
        r_sum = np.zeros(256, dtype=np.float64)
        n_cnt = np.zeros(256, dtype=np.float64)

        for t in range(ln):
            gid = st + t
            if t >= lag:
                last = gid - lag
                prev = picks[last]
                obs = p[last, prev]
                rew = np.clip(1.0 - (obs.max() - obs) / 15.0, 0.0, 1.0)
                # Slight smooth credit to adjacent +-1 beams captures physical ULA mainlobe correlation
                r_sum *= gamma_b
                n_cnt *= gamma_b
                r_sum[prev] += rew
                n_cnt[prev] += 1.0

            j = ix_map[gid]
            if j >= 0:
                prior = b_gps[j] / max(b_gps[j].max(), 1e-12)
                mean_r = np.where(n_cnt > 1e-4, r_sum / np.maximum(n_cnt, 1e-4), 0.0) * (n_cnt / (n_cnt + 0.5))
                bonus = c_ucb * np.sqrt(np.log(n_cnt.sum() + 2.0) / (n_cnt + 0.5))
                score = mean_r + bonus + w_prior * prior
                top5 = np.argpartition(score, -5)[-5:]
                picks[gid] = np.sort(top5)

    return picks[d["ix"]]


class CausalBeamGRU(nn.Module):
    """2-layer causal GRU predicting 256-beam distribution from delayed GPS + lagged 5-probe RF."""

    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, 256)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h)


def _extract_gps_step_feats(d, kappa, theta_gps):
    """Normalize per-target causal GPS kinematics into (N_scored, D_gps) feature array."""
    r = np.clip(d["distance"] / 100.0, 0.0, 2.0)
    spd = np.clip(d["speed"] / 20.0, 0.0, 2.0)
    omg = np.clip(d["omega"] / 2.0, -1.5, 1.5)
    kap = np.clip(np.log1p(kappa) / 4.0, 0.0, 1.5)
    x_raw = d["x"].astype(np.float32)
    # Clip extreme standardized features from joint geometry
    x_clip = np.clip(x_raw, -10.0, 10.0) / 5.0
    feats = np.column_stack(
        [
            np.sin(theta_gps),
            np.cos(theta_gps),
            np.sin(2.0 * theta_gps),
            np.cos(2.0 * theta_gps),
            spd,
            r,
            omg,
            kap,
            x_clip,
        ]
    ).astype(np.float32)
    return feats


def _rf_obs_features(powers_row, probed_beams, has_rf):
    """Encode 5 observed (beam, power) pairs as permutation-free weighted sin/cos + stats (8 dims)."""
    if not has_rf:
        return np.zeros(8, dtype=np.float32)
    obs = powers_row[probed_beams]
    omax = obs.max()
    w = np.exp(np.clip((obs - omax) / 2.0, -30.0, 0.0))
    w /= max(w.sum(), 1e-12)
    s_mean = float(np.sum(w * _BEAM_SIN[probed_beams]))
    c_mean = float(np.sum(w * _BEAM_COS[probed_beams]))
    s2 = float(np.sum(w * np.sin(2.0 * _BEAM_ANG[probed_beams])))
    c2 = float(np.sum(w * np.cos(2.0 * _BEAM_ANG[probed_beams])))
    margin = float(np.clip((omax - np.median(obs)) / 10.0, 0.0, 2.0))
    spread = float(1.0 - np.hypot(s_mean, c_mean))
    rel_lvl = float(np.clip((omax + 70.0) / 40.0, -1.0, 1.5))
    return np.array([1.0, s_mean, c_mean, s2, c2, margin, spread, rel_lvl], dtype=np.float32)


def _build_train_tensors(data_list, feats_list, theta_list, defaults_list, lag, rng):
    """Build padded training sequences (N_seq, T_max, F) using realistic perturbed past 5 probes."""
    seqs_x, seqs_y, seqs_mask = [], [], []
    d_gps = feats_list[0].shape[1]
    max_t = 0

    for d, gf, th, init in zip(data_list, feats_list, theta_list, defaults_list):
        p = d["p"]
        ix_map = np.full(len(p), -1, dtype=int)
        ix_map[d["ix"]] = np.arange(len(d["ix"]))

        for s_idx in range(len(d["starts"])):
            st = int(d["starts"][s_idx])
            ln = int(d["lengths"][s_idx])
            # Valid scored frames start at pos=27
            if ln <= 27:
                continue
            t_len = ln - 27
            max_t = max(max_t, t_len)
            X = np.zeros((t_len, d_gps + 8), dtype=np.float32)
            Y = np.zeros((t_len, 256), dtype=np.float32)

            # Simulate realistic closed-loop probe sets across sequence frames
            sim_picks = np.tile(np.asarray(init[:5], dtype=int), (ln, 1))
            for t in range(27, ln):
                j = ix_map[st + t]
                if t >= 27 and rng.random() < 0.7:
                    # Sample 5 probe beams around true peak or delayed GPS peak with small jitter
                    if rng.random() < 0.75:
                        c = int(np.argmax(p[st + t])) + int(rng.integers(-6, 7))
                    else:
                        c = int(np.round((th[j] + np.pi) / (2.0 * np.pi) * 256.0)) + int(rng.integers(-6, 7))
                    sim_picks[t] = np.sort(((c + np.array([-4, -2, 0, 2, 4])) % 256))
                else:
                    c = int(np.round((th[j] + np.pi) / (2.0 * np.pi) * 256.0))
                    sim_picks[t] = np.sort(((c + np.array([-4, -2, 0, 2, 4])) % 256))

            for k_rel, t in enumerate(range(27, ln)):
                gid = st + t
                j = ix_map[gid]
                X[k_rel, :d_gps] = gf[j]
                if t >= lag:
                    last = gid - lag
                    X[k_rel, d_gps:] = _rf_obs_features(p[last], sim_picks[t - lag], has_rf=True)
                else:
                    X[k_rel, d_gps:] = _rf_obs_features(p[gid], init[:5], has_rf=False)
                pt = p[gid]
                y_soft = np.exp(np.clip((pt - pt.max()) / 3.0, -30.0, 0.0))
                Y[k_rel] = y_soft / max(y_soft.sum(), 1e-12)

            seqs_x.append(X)
            seqs_y.append(Y)

    n_seq = len(seqs_x)
    X_pad = np.zeros((n_seq, max_t, d_gps + 8), dtype=np.float32)
    Y_pad = np.zeros((n_seq, max_t, 256), dtype=np.float32)
    M_pad = np.zeros((n_seq, max_t), dtype=np.float32)
    for i, (x, y) in enumerate(zip(seqs_x, seqs_y)):
        t_i = len(x)
        X_pad[i, :t_i] = x
        Y_pad[i, :t_i] = y
        M_pad[i, :t_i] = 1.0
    return X_pad, Y_pad, M_pad


def train_and_eval_gru(target_s, lag, train_data, train_feats, train_th, test_d, test_feat, defaults):
    """Leave-one-scenario-out PyTorch CUDA GRU trained on source folds, strict closed-loop on test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(218 + target_s * 31 + lag)
    rng = np.random.default_rng(218 + target_s * 31 + lag)

    src_ids = [i for i in SC if i != target_s]
    X_np, Y_np, M_np = _build_train_tensors(
        [train_data[i] for i in src_ids],
        [train_feats[i] for i in src_ids],
        [train_th[i] for i in src_ids],
        [defaults[i] for i in src_ids],
        lag,
        rng,
    )

    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    M_t = torch.from_numpy(M_np).to(device)

    model = CausalBeamGRU(X_np.shape[2], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    batch_size = 64
    model.train()
    n_seq = len(X_t)
    for _ in range(18):
        perm = torch.randperm(n_seq, device=device)
        for st in range(0, n_seq, batch_size):
            idx = perm[st : st + batch_size]
            logits = model(X_t[idx])
            logp = F.log_softmax(logits, dim=-1)
            loss_frame = -(Y_t[idx] * logp).sum(dim=-1) * M_t[idx]
            loss = loss_frame.sum() / M_t[idx].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    # Strictly causal closed-loop autoregressive evaluation on test scenario
    model.eval()
    p = test_d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(defaults[target_s][:5], dtype=int), (n_tot, 1))
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[test_d["ix"]] = np.arange(len(test_d["ix"]))
    d_gps = test_feat.shape[1]

    with torch.no_grad():
        for s_idx in range(len(test_d["starts"])):
            st = int(test_d["starts"][s_idx])
            ln = int(test_d["lengths"][s_idx])
            if ln <= 27:
                continue
            h_state = None
            for t in range(27, ln):
                gid = st + t
                j = ix_map[gid]
                x_step = np.zeros((1, 1, d_gps + 8), dtype=np.float32)
                x_step[0, 0, :d_gps] = test_feat[j]
                if t >= lag:
                    last = gid - lag
                    x_step[0, 0, d_gps:] = _rf_obs_features(p[last], picks[last], has_rf=True)
                logits, h_state = model.gru(torch.from_numpy(x_step).to(device), h_state)
                beam_scores = model.head(logits[0, 0]).cpu().numpy()
                top5 = np.argpartition(beam_scores, -5)[-5:]
                picks[gid] = np.sort(top5)

    return picks[test_d["ix"]]


def _c_gps_from_theta(th):
    return np.round((np.asarray(th) + np.pi) / (2.0 * np.pi) * 256.0).astype(int) % 256


def _extract_res_gps_feats(d, kappa, sigma_beam, theta_gps):
    """Rotation-invariant kinematic context aligned to causal GPS frame (7 dims)."""
    r = np.clip(d["distance"] / 100.0, 0.0, 2.0)
    spd = np.clip(d["speed"] / 20.0, 0.0, 2.0)
    omg = np.clip(d["omega"] / 2.0, -1.5, 1.5)
    kap = np.clip(np.log1p(kappa) / 4.0, 0.0, 1.5)
    sig = np.clip(sigma_beam / 20.0, 0.0, 2.5)
    return np.column_stack([spd, r, omg, kap, sig, np.sin(theta_gps), np.cos(theta_gps)]).astype(np.float32)


def _rel_rf_features(powers_row, probed_beams, c_gps, has_rf):
    """Encode 5 observed probes relative to GPS center beam c_gps + 16-bin histogram (24 dims)."""
    if not has_rf:
        return np.zeros(24, dtype=np.float32)
    obs = powers_row[probed_beams]
    omax = obs.max()
    w = np.exp(np.clip((obs - omax) / 2.0, -30.0, 0.0))
    w /= max(w.sum(), 1e-12)
    rel_idx = (probed_beams - c_gps + 128) % 256
    rel_ang = ((rel_idx - 128) / 256.0) * (2.0 * np.pi)
    s_m = float(np.sum(w * np.sin(rel_ang)))
    c_m = float(np.sum(w * np.cos(rel_ang)))
    s2 = float(np.sum(w * np.sin(2.0 * rel_ang)))
    c2 = float(np.sum(w * np.cos(2.0 * rel_ang)))
    margin = float(np.clip((omax - np.median(obs)) / 10.0, 0.0, 2.0))
    spread = float(1.0 - np.hypot(s_m, c_m))
    rel_lvl = float(np.clip((omax + 70.0) / 40.0, -1.0, 1.5))
    hist16 = np.bincount((rel_idx * 16) // 256, weights=w, minlength=16).astype(np.float32)
    summary = np.array([1.0, s_m, c_m, s2, c2, margin, spread, rel_lvl], dtype=np.float32)
    return np.concatenate([summary, hist16])


def _build_res_train_tensors(data_list, feats_list, c_gps_list, defaults_list, lag, rng):
    """Build padded sequences in GPS-centered relative beam coordinates (index 128 = GPS center)."""
    seqs_x, seqs_y = [], []
    d_gps = feats_list[0].shape[1]
    max_t = 0
    for d, gf, cg, init in zip(data_list, feats_list, c_gps_list, defaults_list):
        p = d["p"]
        ix_map = np.full(len(p), -1, dtype=int)
        ix_map[d["ix"]] = np.arange(len(d["ix"]))
        for s_idx in range(len(d["starts"])):
            st = int(d["starts"][s_idx])
            ln = int(d["lengths"][s_idx])
            if ln <= 27:
                continue
            t_len = ln - 27
            max_t = max(max_t, t_len)
            X = np.zeros((t_len, d_gps + 24), dtype=np.float32)
            Y = np.zeros((t_len, 256), dtype=np.float32)

            sim_picks = np.tile(np.asarray(init[:5], dtype=int), (ln, 1))
            for t in range(27, ln):
                j = ix_map[st + t]
                if rng.random() < 0.70:
                    c = int(np.argmax(p[st + t])) + int(rng.integers(-6, 7))
                else:
                    c = int(cg[j]) + int(rng.integers(-6, 7))
                sim_picks[t] = np.sort((c + np.array([-4, -2, 0, 2, 4])) % 256)

            for k_rel, t in enumerate(range(27, ln)):
                gid = st + t
                j = ix_map[gid]
                X[k_rel, :d_gps] = gf[j]
                if t >= lag:
                    last = gid - lag
                    X[k_rel, d_gps:] = _rel_rf_features(p[last], sim_picks[t - lag], int(cg[j]), has_rf=True)
                pt = p[gid]
                y_soft = np.exp(np.clip((pt - pt.max()) / 3.0, -30.0, 0.0))
                y_soft /= max(y_soft.sum(), 1e-12)
                Y[k_rel] = np.roll(y_soft, 128 - int(cg[j]))
            seqs_x.append(X)
            seqs_y.append(Y)

    n_seq = len(seqs_x)
    X_pad = np.zeros((n_seq, max_t, d_gps + 24), dtype=np.float32)
    Y_pad = np.zeros((n_seq, max_t, 256), dtype=np.float32)
    M_pad = np.zeros((n_seq, max_t), dtype=np.float32)
    for i, (x, y) in enumerate(zip(seqs_x, seqs_y)):
        t_i = len(x)
        X_pad[i, :t_i] = x
        Y_pad[i, :t_i] = y
        M_pad[i, :t_i] = 1.0
    return X_pad, Y_pad, M_pad


def train_and_eval_res_gru(target_s, lag, train_data, train_rfeats, train_cg, test_d, test_rfeat, test_cg, defaults):
    """Leave-one-scenario-out rotation-invariant angle-relative residual CUDA GRU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(512 + target_s * 31 + lag)
    rng = np.random.default_rng(512 + target_s * 31 + lag)

    src_ids = [i for i in SC if i != target_s]
    X_np, Y_np, M_np = _build_res_train_tensors(
        [train_data[i] for i in src_ids],
        [train_rfeats[i] for i in src_ids],
        [train_cg[i] for i in src_ids],
        [defaults[i] for i in src_ids],
        lag,
        rng,
    )
    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    M_t = torch.from_numpy(M_np).to(device)

    model = CausalBeamGRU(X_np.shape[2], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    batch_size = 64
    model.train()
    n_seq = len(X_t)
    for _ in range(20):
        perm = torch.randperm(n_seq, device=device)
        for st in range(0, n_seq, batch_size):
            idx = perm[st : st + batch_size]
            logits = model(X_t[idx])
            logp = F.log_softmax(logits, dim=-1)
            loss_frame = -(Y_t[idx] * logp).sum(dim=-1) * M_t[idx]
            loss = loss_frame.sum() / M_t[idx].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    p = test_d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(defaults[target_s][:5], dtype=int), (n_tot, 1))
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[test_d["ix"]] = np.arange(len(test_d["ix"]))
    d_gps = test_rfeat.shape[1]

    with torch.no_grad():
        for s_idx in range(len(test_d["starts"])):
            st = int(test_d["starts"][s_idx])
            ln = int(test_d["lengths"][s_idx])
            if ln <= 27:
                continue
            h_state = None
            for t in range(27, ln):
                gid = st + t
                j = ix_map[gid]
                cg = int(test_cg[j])
                x_step = np.zeros((1, 1, d_gps + 24), dtype=np.float32)
                x_step[0, 0, :d_gps] = test_rfeat[j]
                if t >= lag:
                    last = gid - lag
                    x_step[0, 0, d_gps:] = _rel_rf_features(p[last], picks[last], cg, has_rf=True)
                logits, h_state = model.gru(torch.from_numpy(x_step).to(device), h_state)
                rel_logits = model.head(logits[0, 0]).cpu().numpy()
                rel_prob = np.exp(rel_logits - rel_logits.max())
                rel_prob /= max(rel_prob.sum(), 1e-12)
                abs_prob = np.roll(rel_prob, cg - 128).astype(np.float32)
                chosen = submodular_greedy_cpu(abs_prob[None, :], _K_GEO, k=5)[0]
                picks[gid] = np.sort(chosen)

    return picks[test_d["ix"]]


def _parse_hms_series(series, pat):
    ext = series.str.extract(pat)[0].str.split("-", expand=True)
    return (ext[0].astype(int) * 3600 + ext[1].astype(int) * 60 + ext[2].astype(float)).to_numpy()


def audit_rgb_timestamps(save_csv=True):
    """Audit raw unit1_rgb5 (front) and unit1_rgb6 (rear) timestamps vs unit1_pwr1 across Scenarios 36-39."""
    root = Path(__file__).resolve().parents[1]
    rows_out = []
    for s in SC:
        df = pd.read_csv(
            root / f"data/raw/scenario{s}/scenario{s}.csv",
            usecols=["abs_index", "unit1_rgb5", "unit1_rgb6", "unit1_pwr1"],
        )
        idx = pd.Index(df["abs_index"])
        t_front = _parse_hms_series(df["unit1_rgb5"], r"frame_([\d\-\.]+)\.jpg")
        t_rgb = _parse_hms_series(df["unit1_rgb6"], r"frame_([\d\-\.]+)\.jpg")
        t_pwr = _parse_hms_series(df["unit1_pwr1"], r"pwr_([\d\-\.]+)\.txt")
        front_eq_pct = float(100.0 * (t_front == t_rgb).mean())

        for split in ("train", "test"):
            d = load_imm_scenario(s, split)
            npz_path = (v.c.DEST if split == "train" else root / "data/processed/locked_eval_v1") / f"{split}_{s}.npz"
            with np.load(npz_path) as f:
                win_rows, win_targets = f["rows"], f["targets"]
            j = d["ix"] - 19
            loc_in = idx.get_indexer(win_rows[j, -1])
            loc_tg = idx.get_indexer(win_targets[d["ix"]])
            assert (loc_in >= 0).all() and (loc_tg >= 0).all()

            dt_same = t_pwr[loc_tg] - t_rgb[loc_tg]
            dt_same = np.where(dt_same < -40000.0, dt_same + 86400.0, dt_same)
            dt_shift24 = t_pwr[loc_tg] - t_rgb[loc_in]
            dt_shift24 = np.where(dt_shift24 < -40000.0, dt_shift24 + 86400.0, dt_shift24)
            dt_f_shift24 = t_pwr[loc_tg] - t_front[loc_in]
            dt_f_shift24 = np.where(dt_f_shift24 < -40000.0, dt_f_shift24 + 86400.0, dt_f_shift24)

            rows_out.append(
                dict(
                    s=s,
                    split=split,
                    n_windows=int(len(d["ix"])),
                    same_row_min_s=float(dt_same.min()),
                    same_row_med_s=float(np.median(dt_same)),
                    shifted24_min_s=float(dt_shift24.min()),
                    shifted24_med_s=float(np.median(dt_shift24)),
                    front_eq_rear_pct=front_eq_pct,
                    front_shifted24_min_s=float(dt_f_shift24.min()),
                )
            )
    audit_df = pd.DataFrame(rows_out)
    assert (audit_df["shifted24_min_s"] >= 1.0).all(), "Rear RGB 24-row shift violates >= 1.0s causal margin!"
    assert (audit_df["front_shifted24_min_s"] >= 1.0).all(), "Front RGB 24-row shift violates >= 1.0s causal margin!"
    if save_csv:
        OUT.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(OUT / "rgb_timestamp_audit.csv", index=False)
    return audit_df


def _morais_raw_order_for_scenario(s, split, d):
    """Apply Morais et al. (2023/2025) official linear GPS extrapolation + AoA mapping on delayed 5-step input."""
    root = Path(__file__).resolve().parents[1]
    npz_path = (v.c.DEST if split == "train" else root / "data/processed/locked_eval_v1") / f"{split}_{s}.npz"
    with np.load(npz_path) as f:
        g = f["gps"]
    j = d["ix"] - 19
    g5 = g[j]  # (N_scored, 5, 6), 0.2 s interval ending 2.4 s before target y[ix]
    rx_pos = g5[:, :, :2]
    tx_pos = g5[:, :, 3:5]
    # Linear extrapolation at x[-1] + 2.4 s using delta_input = 0.2 s slope (interp1d extrapolate)
    est_rx = rx_pos[:, -1] + 12.0 * (rx_pos[:, -1] - rx_pos[:, -2])
    est_tx = tx_pos[:, -1] + 12.0 * (tx_pos[:, -1] - tx_pos[:, -2])

    heading = np.arctan2(est_rx[:, 0] - rx_pos[:, -1, 0], est_rx[:, 1] - rx_pos[:, -1, 1])
    ori_rel = np.arctan2(est_rx[:, 0] - est_tx[:, 0], est_rx[:, 1] - est_tx[:, 1])
    aoa = ((-1.0 * (ori_rel - heading - np.pi / 4.0)) + np.pi) % (2.0 * np.pi) - np.pi
    beam_ori = np.arange(256, dtype=np.float64) / 255.0 * 2.0 * np.pi - np.pi
    return np.argsort(np.abs(aoa[:, None] - beam_ori[None, :]), axis=1)


def run_morais_official_baseline(target_s, train_data, test_d, return_ordered=False):
    """Official Morais et al. competition_benchmark.py baseline with LOSO source-only shift calibration."""
    signed_diffs = []
    for i_s in SC:
        if i_s == target_s:
            continue
        td = train_data[i_s]
        raw_tr = _morais_raw_order_for_scenario(i_s, "train", td)[:, 0]
        y_best = td["power"].argmax(1)
        sd = ((raw_tr - y_best + 128) % 256) - 128
        signed_diffs.append(sd[np.abs(sd) < 5])
    cat = np.concatenate(signed_diffs)
    shift = -int(np.round(np.mean(cat))) if len(cat) else 0

    raw_te = _morais_raw_order_for_scenario(target_s, "test", test_d)
    ordered5 = (raw_te[:, :5] + shift) % 256
    sorted5 = np.sort(ordered5, axis=1)
    if return_ordered:
        return sorted5, ordered5
    return sorted5


class CausalBeamTransformer(nn.Module):
    """2-layer causal self-attention encoder in GPS-centered relative angular coordinates."""

    def __init__(self, in_dim, d_model=128, max_len=256):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, 256)

    def forward(self, x):
        t_len = x.shape[1]
        h = self.in_proj(x) + self.pe[:, :t_len]
        causal_mask = torch.triu(torch.ones(t_len, t_len, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=causal_mask)
        return self.head(h)


def train_and_eval_res_transformer(
    target_s, lag, train_data, train_rfeats, train_cg, test_d, test_rfeat, test_cg, defaults
):
    """Leave-one-scenario-out rotation-invariant causal Transformer (strict closed loop)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(712 + target_s * 31 + lag)
    rng = np.random.default_rng(712 + target_s * 31 + lag)

    src_ids = [i for i in SC if i != target_s]
    X_np, Y_np, M_np = _build_res_train_tensors(
        [train_data[i] for i in src_ids],
        [train_rfeats[i] for i in src_ids],
        [train_cg[i] for i in src_ids],
        [defaults[i] for i in src_ids],
        lag,
        rng,
    )
    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    M_t = torch.from_numpy(M_np).to(device)

    model = CausalBeamTransformer(X_np.shape[2], d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    batch_size = 64
    model.train()
    n_seq = len(X_t)
    for _ in range(20):
        perm = torch.randperm(n_seq, device=device)
        for st in range(0, n_seq, batch_size):
            idx = perm[st : st + batch_size]
            logits = model(X_t[idx])
            logp = F.log_softmax(logits, dim=-1)
            loss_frame = -(Y_t[idx] * logp).sum(dim=-1) * M_t[idx]
            loss = loss_frame.sum() / M_t[idx].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    p = test_d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(defaults[target_s][:5], dtype=int), (n_tot, 1))
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[test_d["ix"]] = np.arange(len(test_d["ix"]))
    d_gps = test_rfeat.shape[1]

    with torch.no_grad():
        for s_idx in range(len(test_d["starts"])):
            st = int(test_d["starts"][s_idx])
            ln = int(test_d["lengths"][s_idx])
            if ln <= 27:
                continue
            x_seq = np.zeros((1, ln - 27, d_gps + 24), dtype=np.float32)
            for k_rel, t in enumerate(range(27, ln)):
                gid = st + t
                j = ix_map[gid]
                cg = int(test_cg[j])
                x_seq[0, k_rel, :d_gps] = test_rfeat[j]
                if t >= lag:
                    last = gid - lag
                    x_seq[0, k_rel, d_gps:] = _rel_rf_features(p[last], picks[last], cg, has_rf=True)
                hist_t = torch.from_numpy(x_seq[:, : k_rel + 1]).to(device)
                rel_logits = model(hist_t)[0, -1].cpu().numpy()
                rel_prob = np.exp(rel_logits - rel_logits.max())
                rel_prob /= max(rel_prob.sum(), 1e-12)
                abs_prob = np.roll(rel_prob, cg - 128).astype(np.float32)
                chosen = submodular_greedy_cpu(abs_prob[None, :], _K_GEO, k=5)[0]
                picks[gid] = np.sort(chosen)

    return picks[test_d["ix"]]


def load_causal_rgb_48(s, split, d, view="rear"):
    """Load strictly 24-row delayed front or rear 96x96 frames via mmap and pool to 48x48 uint8."""
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / f"data/raw/scenario{s}/scenario{s}.csv", usecols=["abs_index"])
    idx = pd.Index(df["abs_index"])
    npz_path = (v.c.DEST if split == "train" else root / "data/processed/locked_eval_v1") / f"{split}_{s}.npz"
    with np.load(npz_path) as f:
        win_rows = f["rows"]
    j = d["ix"] - 19
    loc_in = idx.get_indexer(win_rows[j, -1])
    assert (loc_in >= 0).all()

    if view == "rear":
        npy_path = root / f"data/processed/camera_v1/rear{s}.npy"
    elif view == "front":
        npy_path = root / f"data/processed/publication_v1/rgb{s}.npy"
    else:
        raise ValueError(f"Unknown camera view: {view}")

    mmap_arr = np.load(npy_path, mmap_mode="r")
    assert len(mmap_arr) == len(df), f"Row mismatch for {view} S{s}: {len(mmap_arr)} != {len(df)}"
    n_sc = len(loc_in)
    out = np.empty((n_sc, 3, 48, 48), dtype=np.uint8)
    for st in range(0, n_sc, 2048):
        ed = min(st + 2048, n_sc)
        chunk = np.array(mmap_arr[loc_in[st:ed]], copy=True)
        ten = torch.from_numpy(chunk).permute(0, 3, 1, 2).float()
        pooled = F.avg_pool2d(ten, kernel_size=2, stride=2)
        out[st:ed] = torch.clamp(pooled.round(), 0.0, 255.0).to(torch.uint8).numpy()
    return out


class Vis360CausalBeamGRU(nn.Module):
    """Full-360 panoramic Front+Rear Vision + Angle-Relative GPS + Partial-RF 2-layer GRU."""

    def __init__(self, kin_rf_dim, per_view_dim=16, hidden=128):
        super().__init__()
        self.front_enc = TinyVisEncoder(out_dim=per_view_dim)
        self.rear_enc = TinyVisEncoder(out_dim=per_view_dim)
        self.gru = nn.GRU(kin_rf_dim + 2 * per_view_dim, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, 256)

    def forward(self, x_kin_rf, vf_u8, vr_u8):
        b_sz, t_len, c_ch, h_img, w_img = vf_u8.shape
        vf_f = vf_u8.reshape(b_sz * t_len, c_ch, h_img, w_img).float() / 255.0 - 0.5
        vr_f = vr_u8.reshape(b_sz * t_len, c_ch, h_img, w_img).float() / 255.0 - 0.5
        ef = self.front_enc(vf_f).reshape(b_sz, t_len, -1)
        er = self.rear_enc(vr_f).reshape(b_sz, t_len, -1)
        feat = torch.cat([x_kin_rf, ef, er], dim=-1)
        h, _ = self.gru(feat)
        return self.head(h)


def _build_vis360_train_tensors(data_list, feats_list, front_list, rear_list, c_gps_list, defaults_list, lag, rng):
    """Build sequence-aligned (X_kin_rf, Front_u8, Rear_u8, Y_rel, Mask) training tensors."""
    seqs_x, seqs_vf, seqs_vr, seqs_y = [], [], [], []
    d_gps = feats_list[0].shape[1]
    max_t = 0
    for d, gf, vf, vr, cg, init in zip(data_list, feats_list, front_list, rear_list, c_gps_list, defaults_list):
        p = d["p"]
        ix_map = np.full(len(p), -1, dtype=int)
        ix_map[d["ix"]] = np.arange(len(d["ix"]))
        for s_idx in range(len(d["starts"])):
            st = int(d["starts"][s_idx])
            ln = int(d["lengths"][s_idx])
            if ln <= 27:
                continue
            t_len = ln - 27
            max_t = max(max_t, t_len)
            X = np.zeros((t_len, d_gps + 24), dtype=np.float32)
            Vf = np.zeros((t_len, 3, 48, 48), dtype=np.uint8)
            Vr = np.zeros((t_len, 3, 48, 48), dtype=np.uint8)
            Y = np.zeros((t_len, 256), dtype=np.float32)

            sim_picks = np.tile(np.asarray(init[:5], dtype=int), (ln, 1))
            for t in range(27, ln):
                j = ix_map[st + t]
                if rng.random() < 0.70:
                    c = int(np.argmax(p[st + t])) + int(rng.integers(-6, 7))
                else:
                    c = int(cg[j]) + int(rng.integers(-6, 7))
                sim_picks[t] = np.sort((c + np.array([-4, -2, 0, 2, 4])) % 256)

            for k_rel, t in enumerate(range(27, ln)):
                gid = st + t
                j = ix_map[gid]
                X[k_rel, :d_gps] = gf[j]
                Vf[k_rel] = vf[j]
                Vr[k_rel] = vr[j]
                if t >= lag:
                    last = gid - lag
                    X[k_rel, d_gps:] = _rel_rf_features(p[last], sim_picks[t - lag], int(cg[j]), has_rf=True)
                pt = p[gid]
                y_soft = np.exp(np.clip((pt - pt.max()) / 3.0, -30.0, 0.0))
                y_soft /= max(y_soft.sum(), 1e-12)
                Y[k_rel] = np.roll(y_soft, 128 - int(cg[j]))
            seqs_x.append(X)
            seqs_vf.append(Vf)
            seqs_vr.append(Vr)
            seqs_y.append(Y)

    n_seq = len(seqs_x)
    X_pad = np.zeros((n_seq, max_t, d_gps + 24), dtype=np.float32)
    Vf_pad = np.zeros((n_seq, max_t, 3, 48, 48), dtype=np.uint8)
    Vr_pad = np.zeros((n_seq, max_t, 3, 48, 48), dtype=np.uint8)
    Y_pad = np.zeros((n_seq, max_t, 256), dtype=np.float32)
    M_pad = np.zeros((n_seq, max_t), dtype=np.float32)
    for i, (x, imf, imr, y) in enumerate(zip(seqs_x, seqs_vf, seqs_vr, seqs_y)):
        t_i = len(x)
        X_pad[i, :t_i] = x
        Vf_pad[i, :t_i] = imf
        Vr_pad[i, :t_i] = imr
        Y_pad[i, :t_i] = y
        M_pad[i, :t_i] = 1.0
    return X_pad, Vf_pad, Vr_pad, Y_pad, M_pad


def train_and_eval_vis360_gru(
    target_s, lag, train_data, train_rfeats, train_vf, train_vr, train_cg, test_d, test_rfeat, test_vf, test_vr, test_cg, defaults
):
    """Leave-one-scenario-out Full-360 Front+Rear RGB + Angle-Relative GPS + Partial-RF GRU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1012 + target_s * 31 + lag)
    rng = np.random.default_rng(1012 + target_s * 31 + lag)

    src_ids = [i for i in SC if i != target_s]
    X_np, Vf_np, Vr_np, Y_np, M_np = _build_vis360_train_tensors(
        [train_data[i] for i in src_ids],
        [train_rfeats[i] for i in src_ids],
        [train_vf[i] for i in src_ids],
        [train_vr[i] for i in src_ids],
        [train_cg[i] for i in src_ids],
        [defaults[i] for i in src_ids],
        lag,
        rng,
    )
    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    M_t = torch.from_numpy(M_np).to(device)

    model = Vis360CausalBeamGRU(X_np.shape[2], per_view_dim=16, hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    batch_size = 16
    model.train()
    n_seq = len(X_t)
    for _ in range(16):
        perm = torch.randperm(n_seq, device=device)
        perm_cpu = perm.cpu().numpy()
        for st in range(0, n_seq, batch_size):
            idx_g = perm[st : st + batch_size]
            idx_c = perm_cpu[st : st + batch_size]
            vf_b = torch.from_numpy(Vf_np[idx_c]).to(device, non_blocking=False)
            vr_b = torch.from_numpy(Vr_np[idx_c]).to(device, non_blocking=False)
            logits = model(X_t[idx_g], vf_b, vr_b)
            logp = F.log_softmax(logits, dim=-1)
            loss_frame = -(Y_t[idx_g] * logp).sum(dim=-1) * M_t[idx_g]
            loss = loss_frame.sum() / M_t[idx_g].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    p = test_d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(defaults[target_s][:5], dtype=int), (n_tot, 1))
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[test_d["ix"]] = np.arange(len(test_d["ix"]))
    d_gps = test_rfeat.shape[1]

    n_test = len(test_vf)
    vis_emb_all = np.empty((n_test, 32), dtype=np.float32)
    with torch.no_grad():
        for st_e in range(0, n_test, 256):
            ed_e = min(st_e + 256, n_test)
            imf = torch.from_numpy(test_vf[st_e:ed_e]).to(device).float() / 255.0 - 0.5
            imr = torch.from_numpy(test_vr[st_e:ed_e]).to(device).float() / 255.0 - 0.5
            vis_emb_all[st_e:ed_e, :16] = model.front_enc(imf).cpu().numpy()
            vis_emb_all[st_e:ed_e, 16:] = model.rear_enc(imr).cpu().numpy()

        for s_idx in range(len(test_d["starts"])):
            st = int(test_d["starts"][s_idx])
            ln = int(test_d["lengths"][s_idx])
            if ln <= 27:
                continue
            h_state = None
            for t in range(27, ln):
                gid = st + t
                j = ix_map[gid]
                cg = int(test_cg[j])
                x_step = np.zeros((1, 1, d_gps + 24 + 32), dtype=np.float32)
                x_step[0, 0, :d_gps] = test_rfeat[j]
                if t >= lag:
                    last = gid - lag
                    x_step[0, 0, d_gps : d_gps + 24] = _rel_rf_features(p[last], picks[last], cg, has_rf=True)
                x_step[0, 0, d_gps + 24 :] = vis_emb_all[j]
                logits, h_state = model.gru(torch.from_numpy(x_step).to(device), h_state)
                rel_logits = model.head(logits[0, 0]).cpu().numpy()
                rel_prob = np.exp(rel_logits - rel_logits.max())
                rel_prob /= max(rel_prob.sum(), 1e-12)
                abs_prob = np.roll(rel_prob, cg - 128).astype(np.float32)
                chosen = submodular_greedy_cpu(abs_prob[None, :], _K_GEO, k=5)[0]
                picks[gid] = np.sort(chosen)

    return picks[test_d["ix"]]


class TinyVisEncoder(nn.Module):
    """Compact azimuthal CNN preserving 6 horizontal sectors from 48x48 RGB frames."""

    def __init__(self, out_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 6)),
            nn.Flatten(),
            nn.Linear(192, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, img_f):
        return self.net(img_f)


class VisCausalBeamGRU(nn.Module):
    """Causal Vision + Angle-Relative GPS + Partial-RF 2-layer GRU beam predictor."""

    def __init__(self, kin_rf_dim, vis_dim=24, hidden=128):
        super().__init__()
        self.vis_enc = TinyVisEncoder(out_dim=vis_dim)
        self.gru = nn.GRU(kin_rf_dim + vis_dim, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, 256)

    def forward(self, x_kin_rf, vis_u8):
        b_sz, t_len, c_ch, h_img, w_img = vis_u8.shape
        img_f = vis_u8.reshape(b_sz * t_len, c_ch, h_img, w_img).float() / 255.0 - 0.5
        v_emb = self.vis_enc(img_f).reshape(b_sz, t_len, -1)
        feat = torch.cat([x_kin_rf, v_emb], dim=-1)
        h, _ = self.gru(feat)
        return self.head(h)


def _build_vis_train_tensors(data_list, feats_list, vis_list, c_gps_list, defaults_list, lag, rng):
    """Build sequence-aligned (X_kin_rf, Vis_uint8, Y_rel, Mask) training tensors."""
    seqs_x, seqs_v, seqs_y = [], [], []
    d_gps = feats_list[0].shape[1]
    max_t = 0
    for d, gf, vf, cg, init in zip(data_list, feats_list, vis_list, c_gps_list, defaults_list):
        p = d["p"]
        ix_map = np.full(len(p), -1, dtype=int)
        ix_map[d["ix"]] = np.arange(len(d["ix"]))
        for s_idx in range(len(d["starts"])):
            st = int(d["starts"][s_idx])
            ln = int(d["lengths"][s_idx])
            if ln <= 27:
                continue
            t_len = ln - 27
            max_t = max(max_t, t_len)
            X = np.zeros((t_len, d_gps + 24), dtype=np.float32)
            V = np.zeros((t_len, 3, 48, 48), dtype=np.uint8)
            Y = np.zeros((t_len, 256), dtype=np.float32)

            sim_picks = np.tile(np.asarray(init[:5], dtype=int), (ln, 1))
            for t in range(27, ln):
                j = ix_map[st + t]
                if rng.random() < 0.70:
                    c = int(np.argmax(p[st + t])) + int(rng.integers(-6, 7))
                else:
                    c = int(cg[j]) + int(rng.integers(-6, 7))
                sim_picks[t] = np.sort((c + np.array([-4, -2, 0, 2, 4])) % 256)

            for k_rel, t in enumerate(range(27, ln)):
                gid = st + t
                j = ix_map[gid]
                X[k_rel, :d_gps] = gf[j]
                V[k_rel] = vf[j]
                if t >= lag:
                    last = gid - lag
                    X[k_rel, d_gps:] = _rel_rf_features(p[last], sim_picks[t - lag], int(cg[j]), has_rf=True)
                pt = p[gid]
                y_soft = np.exp(np.clip((pt - pt.max()) / 3.0, -30.0, 0.0))
                y_soft /= max(y_soft.sum(), 1e-12)
                Y[k_rel] = np.roll(y_soft, 128 - int(cg[j]))
            seqs_x.append(X)
            seqs_v.append(V)
            seqs_y.append(Y)

    n_seq = len(seqs_x)
    X_pad = np.zeros((n_seq, max_t, d_gps + 24), dtype=np.float32)
    V_pad = np.zeros((n_seq, max_t, 3, 48, 48), dtype=np.uint8)
    Y_pad = np.zeros((n_seq, max_t, 256), dtype=np.float32)
    M_pad = np.zeros((n_seq, max_t), dtype=np.float32)
    for i, (x, img, y) in enumerate(zip(seqs_x, seqs_v, seqs_y)):
        t_i = len(x)
        X_pad[i, :t_i] = x
        V_pad[i, :t_i] = img
        Y_pad[i, :t_i] = y
        M_pad[i, :t_i] = 1.0
    return X_pad, V_pad, Y_pad, M_pad


def train_and_eval_vis_gru(
    target_s, lag, train_data, train_rfeats, train_vis, train_cg, test_d, test_rfeat, test_vis, test_cg, defaults
):
    """Leave-one-scenario-out Causal Vision (RGB) + Angle-Relative GPS + Partial-RF GRU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(912 + target_s * 31 + lag)
    rng = np.random.default_rng(912 + target_s * 31 + lag)

    src_ids = [i for i in SC if i != target_s]
    X_np, V_np, Y_np, M_np = _build_vis_train_tensors(
        [train_data[i] for i in src_ids],
        [train_rfeats[i] for i in src_ids],
        [train_vis[i] for i in src_ids],
        [train_cg[i] for i in src_ids],
        [defaults[i] for i in src_ids],
        lag,
        rng,
    )
    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    M_t = torch.from_numpy(M_np).to(device)

    model = VisCausalBeamGRU(X_np.shape[2], vis_dim=24, hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    batch_size = 16
    model.train()
    n_seq = len(X_t)
    for _ in range(16):
        perm = torch.randperm(n_seq, device=device)
        perm_cpu = perm.cpu().numpy()
        for st in range(0, n_seq, batch_size):
            idx_g = perm[st : st + batch_size]
            idx_c = perm_cpu[st : st + batch_size]
            v_b = torch.from_numpy(V_np[idx_c]).to(device, non_blocking=False)
            logits = model(X_t[idx_g], v_b)
            logp = F.log_softmax(logits, dim=-1)
            loss_frame = -(Y_t[idx_g] * logp).sum(dim=-1) * M_t[idx_g]
            loss = loss_frame.sum() / M_t[idx_g].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    model.eval()
    p = test_d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(defaults[target_s][:5], dtype=int), (n_tot, 1))
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[test_d["ix"]] = np.arange(len(test_d["ix"]))
    d_gps = test_rfeat.shape[1]

    # Pre-encode strictly causal test camera frames (rows[j, -1]) with frozen CNN before closed loop.
    n_test = len(test_vis)
    vis_emb_all = np.empty((n_test, 24), dtype=np.float32)
    with torch.no_grad():
        for st_e in range(0, n_test, 256):
            ed_e = min(st_e + 256, n_test)
            img_b = torch.from_numpy(test_vis[st_e:ed_e]).to(device).float() / 255.0 - 0.5
            vis_emb_all[st_e:ed_e] = model.vis_enc(img_b).cpu().numpy()

        for s_idx in range(len(test_d["starts"])):
            st = int(test_d["starts"][s_idx])
            ln = int(test_d["lengths"][s_idx])
            if ln <= 27:
                continue
            h_state = None
            for t in range(27, ln):
                gid = st + t
                j = ix_map[gid]
                cg = int(test_cg[j])
                x_step = np.zeros((1, 1, d_gps + 24 + 24), dtype=np.float32)
                x_step[0, 0, :d_gps] = test_rfeat[j]
                if t >= lag:
                    last = gid - lag
                    x_step[0, 0, d_gps : d_gps + 24] = _rel_rf_features(p[last], picks[last], cg, has_rf=True)
                x_step[0, 0, d_gps + 24 :] = vis_emb_all[j]
                logits, h_state = model.gru(torch.from_numpy(x_step).to(device), h_state)
                rel_logits = model.head(logits[0, 0]).cpu().numpy()
                rel_prob = np.exp(rel_logits - rel_logits.max())
                rel_prob /= max(rel_prob.sum(), 1e-12)
                abs_prob = np.roll(rel_prob, cg - 128).astype(np.float32)
                chosen = submodular_greedy_cpu(abs_prob[None, :], _K_GEO, k=5)[0]
                picks[gid] = np.sort(chosen)

    return picks[test_d["ix"]]


def _linucb_ctx(rfeat_row, rf_sum8):
    """Build 10-dim normalized kinematic + lagged RF context vector for LinUCB arms."""
    # rfeat_row[:5] = [spd, r, omg, kap, sig_b]; rf_sum8 = [has_rf, s_m, c_m, ..., margin, spread, rel_lvl]
    has_rf = float(rf_sum8[0])
    s_m = float(rf_sum8[1])
    c_m = float(rf_sum8[2])
    marg = float(rf_sum8[5])
    return np.array(
        [
            1.0,
            float(rfeat_row[0]),
            float(rfeat_row[1]),
            float(rfeat_row[2]),
            float(rfeat_row[3]),
            float(rfeat_row[4]),
            has_rf,
            marg,
            s_m,
            c_m,
        ],
        dtype=np.float64,
    )


def run_linucb_bandit(target_s, lag, train_data, train_rfeats, train_cg, test_d, test_rfeat, test_cg, defaults):
    """Contextual LinUCB bandit over 65 GPS-relative beam offsets (warm-started LOSO, online discounted)."""
    offsets = np.arange(-32, 33, dtype=int)
    n_arms = len(offsets)
    d_ctx = 10
    lam = 10.0

    # 1) Ridge prior fit strictly on the 3 source training scenarios (no test leakage).
    xtx = np.broadcast_to(lam * np.eye(d_ctx, dtype=np.float64), (n_arms, d_ctx, d_ctx)).copy()
    xty = np.zeros((n_arms, d_ctx), dtype=np.float64)
    src_ids = [i for i in SC if i != target_s]
    rng = np.random.default_rng(1200 + target_s * 31 + lag)
    for i_s in src_ids:
        td = train_data[i_s]
        tf = train_rfeats[i_s]
        tcg = train_cg[i_s]
        tp = td["p"]
        ix_map_s = np.full(len(tp), -1, dtype=int)
        ix_map_s[td["ix"]] = np.arange(len(td["ix"]))
        for s_idx in range(len(td["starts"])):
            st = int(td["starts"][s_idx])
            ln = int(td["lengths"][s_idx])
            for t in range(27, ln):
                gid = st + t
                j = ix_map_s[gid]
                cg = int(tcg[j])
                if t >= lag:
                    last = gid - lag
                    c_sim = cg + int(rng.integers(-5, 6))
                    sim_p = np.sort((c_sim + np.array([-4, -2, 0, 2, 4])) % 256)
                    rf_s = _rel_rf_features(tp[last], sim_p, cg, has_rf=True)[:8]
                else:
                    rf_s = np.zeros(8, dtype=np.float32)
                z = _linucb_ctx(tf[j], rf_s)
                arms_abs = (cg + offsets) % 256
                pt = tp[gid]
                rew_arms = np.clip(1.0 - (pt.max() - pt[arms_abs]) / 15.0, 0.0, 1.0)
                zz = np.outer(z, z)
                xtx += zz[None, :, :]
                xty += rew_arms[:, None] * z[None, :]

    w_prior = np.linalg.solve(xtx, xty[:, :, None])[:, :, 0]  # (65, 10)

    # 2) Strictly causal closed-loop online LinUCB rollout on target test scenario.
    p = test_d["p"]
    n_tot = len(p)
    picks = np.tile(np.asarray(defaults[target_s][:5], dtype=int), (n_tot, 1))
    ix_map = np.full(n_tot, -1, dtype=int)
    ix_map[test_d["ix"]] = np.arange(len(test_d["ix"]))

    gamma_b = 0.96 if lag == 1 else (0.94 if lag == 5 else 0.90)
    c_ucb = 0.25
    prior_prec = lam * np.eye(d_ctx, dtype=np.float64)
    prior_rhs = lam * w_prior

    for s_idx in range(len(test_d["starts"])):
        st = int(test_d["starts"][s_idx])
        ln = int(test_d["lengths"][s_idx])
        a_prec = np.broadcast_to(prior_prec, (n_arms, d_ctx, d_ctx)).copy()
        b_vec = prior_rhs.copy()
        ctx_hist = {}

        for t in range(ln):
            gid = st + t
            if t >= lag and (gid - lag) in ctx_hist:
                last = gid - lag
                z_prev, cg_prev = ctx_hist[last]
                prev_beams = picks[last]
                obs = p[last, prev_beams]
                rew = np.clip(1.0 - (obs.max() - obs) / 15.0, 0.0, 1.0)
                # Discount precision toward prior (shrinks stale history cleanly)
                a_prec = gamma_b * a_prec + (1.0 - gamma_b) * prior_prec[None, :, :]
                b_vec = gamma_b * b_vec + (1.0 - gamma_b) * prior_rhs
                zz = np.outer(z_prev, z_prev)
                for b_idx, r_val in zip(prev_beams, rew):
                    delta = int((b_idx - cg_prev + 128) % 256 - 128)
                    if -32 <= delta <= 32:
                        arm = delta + 32
                        a_prec[arm] += zz
                        b_vec[arm] += float(r_val) * z_prev

            j = ix_map[gid]
            if j >= 0:
                cg = int(test_cg[j])
                if t >= lag:
                    last = gid - lag
                    rf_s = _rel_rf_features(p[last], picks[last], cg, has_rf=True)[:8]
                else:
                    rf_s = np.zeros(8, dtype=np.float32)
                z = _linucb_ctx(test_rfeat[j], rf_s)
                ctx_hist[gid] = (z, cg)

                # Solve A * theta = b and A * inv_z = z jointly
                rhs = np.concatenate([b_vec[:, :, None], np.broadcast_to(z[None, :, None], (n_arms, d_ctx, 1))], axis=2)
                sol = np.linalg.solve(a_prec, rhs)
                theta_hat = sol[:, :, 0]
                a_inv_z = sol[:, :, 1]
                mean_pred = theta_hat @ z
                var_pred = np.maximum(a_inv_z @ z, 0.0)
                ucb = np.maximum(mean_pred + c_ucb * np.sqrt(var_pred), 0.0)

                prob = np.full(256, 1e-4, dtype=np.float32)
                arms_abs = (cg + offsets) % 256
                prob[arms_abs] = np.exp(np.clip((ucb - ucb.max()) * 6.0, -20.0, 0.0))
                prob /= max(prob.sum(), 1e-12)
                chosen = submodular_greedy_cpu(prob[None, :], _K_GEO, k=5)[0]
                picks[gid] = np.sort(chosen)

    return picks[test_d["ix"]]


def paired_external_bootstrap(combined_raw):
    """4,000-draw paired block bootstrap + exact 2^K sign-flip FWER vs external baselines."""
    rng = np.random.default_rng(218)
    pairs = [
        (1, "morais_official_gps"),
        (1, "vis360_gru_rf_gps1"),
        (1, "vis_gru_rf_gps1"),
        (1, "trans_rf_gps1"),
        (1, "res_gru_rf_gps1"),
        (1, "gru_rf_gps1"),
        (1, "ekf_rf_gps1"),
        (1, "linucb_rf_gps1"),
        (1, "ucb_bandit1"),
        (5, "vis360_gru_rf_gps5"),
        (5, "vis_gru_rf_gps5"),
        (5, "trans_rf_gps5"),
        (5, "res_gru_rf_gps5"),
        (5, "gru_rf_gps5"),
        (5, "ekf_rf_gps5"),
        (5, "linucb_rf_gps5"),
        (5, "ucb_bandit5"),
        (24, "vis360_gru_rf_gps24"),
        (24, "vis_gru_rf_gps24"),
        (24, "trans_rf_gps24"),
        (24, "res_gru_rf_gps24"),
        (24, "gru_rf_gps24"),
        (24, "ekf_rf_gps24"),
        (24, "linucb_rf_gps24"),
        (24, "ucb_bandit24"),
    ]
    rows = []
    n_comp = len(pairs)
    for grp, part in combined_raw.groupby("group"):
        frame = part.groupby(["s", "block", "n", "method"])[MET].mean().unstack()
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
        p_s = pd.Series(np.mean(point, 0), index=frame.columns)
        boot = pd.DataFrame(np.mean(draws, 0), columns=frame.columns)

        lo_q = 100.0 * (0.025 / n_comp)
        hi_q = 100.0 * (1.0 - 0.025 / n_comp)

        for m in MET:
            fam_rows = []
            fam_pts = []
            fam_boots = []
            fam_u = []
            for lag, ref in pairs:
                meth = f"imm_bayes{lag}"
                delta = float(p_s[m][meth] - p_s[m][ref])
                d_boot = (boot[m][meth] - boot[m][ref]).to_numpy()
                lo, hi = np.percentile(d_boot, [2.5, 97.5])
                slo, shi = np.percentile(d_boot, [lo_q, hi_q])
                fam_pts.append(delta)
                fam_boots.append(d_boot)
                fam_u.append(w_blk * (frame[m][meth].to_numpy(dtype=np.float64) - frame[m][ref].to_numpy(dtype=np.float64)))
                fam_rows.append(
                    dict(
                        group=grp,
                        metric=m,
                        ref=ref,
                        method=meth,
                        delta=delta,
                        low=float(lo),
                        high=float(hi),
                        bonf_low=float(slo),
                        bonf_high=float(shi),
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


def compute_official_challenge_metrics(sc_preds, test_data):
    """Evaluate official Morais challenge metrics without conflating closed-loop and open-loop Top-1."""
    rows = []
    for s in SC:
        p = test_data[s]["power"]
        sorted_true = np.argsort(-p, axis=1)
        b_star = sorted_true[:, 0]
        p_star = p[np.arange(len(p)), b_star]

        for method, (ids, open_top1, category) in sc_preds[s].items():
            p_probes = np.take_along_axis(p, ids, axis=1)
            best_col = p_probes.argmax(1)
            b_sel = ids[np.arange(len(p)), best_col]
            p_sel = p_probes[np.arange(len(p)), best_col]
            gap = p_star - p_sel

            cd = np.abs(b_sel - b_star)
            cd = np.minimum(cd, 256 - cd)
            in_set_top5 = np.any(ids == b_star[:, None], axis=1)
            sel_top1 = b_sel == b_star
            sel_top3 = np.any(sorted_true[:, :3] == b_sel[:, None], axis=1)
            sel_top5 = np.any(sorted_true[:, :5] == b_sel[:, None], axis=1)

            row = dict(
                s=s,
                method=method,
                category=category,
                cov_3db_pct=float(100.0 * (gap <= 3.0).mean()),
                apl_probed5_db=float(-gap.mean()),
                exact_best_in5_pct=float(100.0 * in_set_top5.mean()),
                sel_top1_pct=float(100.0 * sel_top1.mean()),
                sel_in_true_top3_pct=float(100.0 * sel_top3.mean()),
                sel_in_true_top5_pct=float(100.0 * sel_top5.mean()),
                mean_circ_dist_beams=float(cd.mean()),
            )
            if open_top1 is not None:
                row["open_top1_pct"] = float(100.0 * (open_top1 == b_star).mean())
                row["open_apl1_db"] = float((p[np.arange(len(p)), open_top1] - p_star).mean())
            else:
                # Never substitute post-probing Top-1 into open-loop fields when unavailable
                row["open_top1_pct"] = np.nan
                row["open_apl1_db"] = np.nan
            rows.append(row)

    df = pd.DataFrame(rows)
    num_cols = [
        "cov_3db_pct",
        "apl_probed5_db",
        "exact_best_in5_pct",
        "sel_top1_pct",
        "sel_in_true_top3_pct",
        "sel_in_true_top5_pct",
        "mean_circ_dist_beams",
        "open_top1_pct",
        "open_apl1_db",
    ]
    return (
        df.groupby(["method", "category"], as_index=False)[num_cols]
        .mean()
        .sort_values("cov_3db_pct", ascending=False)
    )


def benchmark_complexity_profile(test_d, kernel, reg, default):
    """Profile complete single-frame streaming p50/p95/p99 latency and full persistent memory."""
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_util = kernel[2]
    et = reg[2]
    n_tree_nodes = int(sum(t.tree_.node_count for t in et.estimators_))
    tree_bytes = sum(
        t.tree_.value.nbytes
        + t.tree_.children_left.nbytes
        + t.tree_.children_right.nbytes
        + t.tree_.feature.nbytes
        + t.tree_.threshold.nbytes
        for t in et.estimators_
    )
    kernel_state_bytes = 256 * 256 * 4 + 256 * 8 + 128

    idx_grid = np.arange(256)[None, :, None]
    beam_per_rad = 256.0 / (2.0 * np.pi)
    xy = test_d["xy"]
    prev_probes = np.asarray(default[:5], dtype=int)[None, :]
    n_frames = 200
    n_warm = 20
    first_idx = int(test_d["block_meta"][0][1])

    def _imm_step_scalar(k_idx, anchor, m_vec, v_smooth):
        lat0 = xy[k_idx, 0]
        rad = np.deg2rad(1.0) * 6371000.0
        scale = np.array([rad, rad * np.cos(np.deg2rad(lat0))], dtype=np.float64)
        k2 = max(first_idx, k_idx - 2)
        d2 = xy[k_idx] - xy[k2]
        d2_m = float(np.linalg.norm(d2 * scale))
        v_inst = d2_m / (0.1 * max(k_idx - k2, 1))
        v_smooth = 0.7 * v_smooth + 0.3 * v_inst
        p_move = 1.0 / (1.0 + np.exp(-np.clip((v_smooth - 2.0) / 0.35, -20.0, 20.0)))
        m_vec = m_vec * ((1.0 - p_move) * 0.999 + p_move * 0.20)
        da = xy[k_idx] - anchor
        da_m = float(np.linalg.norm(da * scale))
        if da_m >= 3.0 and np.linalg.norm(da) > 0.0:
            m_vec = m_vec + min((da_m / 0.75) ** 2, 25.0) * (da / np.linalg.norm(da))
            anchor = xy[k_idx].copy()
        psi_out = float(np.arctan2(m_vec[0], m_vec[1])) if np.linalg.norm(m_vec) > 1e-6 else 0.0
        kap_out = max(float(np.linalg.norm(m_vec)), 0.25)
        return psi_out, kap_out, anchor, m_vec, v_smooth

    def _run_full_ac_bayes(gate_mode="gauss", use_trees=True):
        anchor = xy[first_idx].copy()
        m_vec = np.zeros(2, dtype=np.float64)
        v_smooth = 0.0
        bel = np.full((1, 256), 1.0 / 256.0, dtype=np.float64)
        times_ms = []
        for i in range(n_warm + n_frames):
            t0 = time.perf_counter()
            k_gps = min(first_idx + i + 27, len(xy) - 1)
            psi_i, kap_i, anchor, m_vec, v_smooth = _imm_step_scalar(k_gps, anchor, m_vec, v_smooth)
            theta_i = psi_i - float(test_d["bearing"][i]) + np.pi / 4.0
            grid_ang = np.linspace(-np.pi, np.pi, 256)
            dist_i = np.abs((theta_i - grid_ang + np.pi) % (2.0 * np.pi) - np.pi)[None, :].astype("f")
            if use_trees:
                sub_d = dict(x=test_d["x"][i : i + 1], m=test_d["m"][i : i + 1], distance=test_d["distance"][i : i + 1])
                menu_i, bg_i, sb_i = build_gps_prior(sub_d, dist_i, np.array([kap_i]), reg)
            else:
                sub_d = dict(distance=test_d["distance"][i : i + 1])
                bg_i, sb_i = build_geometric_gps_prior(sub_d, dist_i, np.array([kap_i]))
                menu_i = None

            obs_i = np.take_along_axis(test_d["power"][i : i + 1], prev_probes, axis=1)
            w_obs = np.exp(np.clip((obs_i - obs_i.max(1, keepdims=True)) / 2.0, -30.0, 0.0))
            w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
            marg = obs_i.max(1) - np.median(obs_i, axis=1)
            ang_rate = np.sqrt((test_d["speed"][i : i + 1] / np.maximum(test_d["distance"][i : i + 1], 5.0)) ** 2 + test_d["omega"][i : i + 1] ** 2 + 0.04)
            sig_d = np.sqrt(4.0 + 1.5 * (0.1 * beam_per_rad * ang_rate) ** 2)
            bp = _circular_diffuse(bel, sig_d)
            cd = np.minimum(np.abs(idx_grid - prev_probes[:, None, :]), 256 - np.abs(idx_grid - prev_probes[:, None, :]))
            lik = np.where(marg < 1.0, 0.15, 0.02)[:, None] + (np.exp(-0.5 * (cd / 3.0) ** 2) * w_obs[:, None, :]).sum(2)
            brf = bp * lik
            brf /= np.maximum(brf.sum(1, keepdims=True), 1e-12)
            if gate_mode == "bayes_resp":
                ov = (lik * bg_i).sum(1)
                gate = (0.85 * ov) / np.maximum(0.85 * ov + 0.15 * (np.maximum(lik.sum(1), 1e-18) / 256.0), 1e-18)
            else:
                di = np.abs(brf.argmax(1) - bg_i.argmax(1))
                di = np.minimum(di, 256 - di)
                gate = np.where((marg > 2.5) & (sig_d < 10.0), np.exp(-0.5 * (di / 10.0) ** 2), 1.0)
            prf = np.where(marg < 1.0, 0.35, 1.0) / (sig_d ** 2 + 4.0)
            pgps = gate / (sb_i ** 2 + 4.0)
            wg = np.clip(pgps / (pgps + prf), 0.05, 0.97)[:, None]
            bf = (1.0 - wg) * brf + wg * bg_i
            bf /= np.maximum(bf.sum(1, keepdims=True), 1e-12)
            bel = bf
            ch = submodular_greedy_cpu(bf, m_util, k=5)
            if menu_i is not None:
                c_sw = merge(brf.argmax(1)[:, None], menu_i, 5)
                ug = _eval_set_utility(bf, m_util, ch)
                um = _eval_set_utility(bf, m_util, menu_i)
                us = _eval_set_utility(bf, m_util, c_sw)
                alt = np.where((us > um)[:, None], c_sw, menu_i)
                ch = np.where((np.maximum(us, um) > ug)[:, None], alt, ch)
            t1 = time.perf_counter()
            if i >= n_warm:
                times_ms.append(1000.0 * (t1 - t0))
        return np.percentile(times_ms, [50.0, 95.0, 99.0])

    rows = []
    full_mem_kb = round((kernel_state_bytes + tree_bytes) / 1024.0, 1)
    p50, p95, p99 = _run_full_ac_bayes("gauss", use_trees=True)
    rows.append(dict(method="AC-Bayes (Full Streaming, CPU)", category="Proposed Closed-Loop Tracker", params_count=0, tree_nodes_count=n_tree_nodes, state_memory_kb=full_mem_kb, cpu_p50_ms=p50, cpu_p95_ms=p95, cpu_p99_ms=p99, gpu_p50_ms=np.nan))

    p50r, p95r, p99r = _run_full_ac_bayes("bayes_resp", use_trees=True)
    rows.append(dict(method="AC-Bayes-Resp (Full Streaming, CPU)", category="Proposed Closed-Loop Tracker", params_count=0, tree_nodes_count=n_tree_nodes, state_memory_kb=full_mem_kb, cpu_p50_ms=p50r, cpu_p95_ms=p95r, cpu_p99_ms=p99r, gpu_p50_ms=np.nan))

    p50g, p95g, p99g = _run_full_ac_bayes("gauss", use_trees=False)
    rows.append(dict(method="AC-Bayes-Geom (0 Trees, Full Streaming, CPU)", category="Internal Control", params_count=0, tree_nodes_count=0, state_memory_kb=round(kernel_state_bytes / 1024.0, 1), cpu_p50_ms=p50g, cpu_p95_ms=p95g, cpu_p99_ms=p99g, gpu_p50_ms=np.nan))

    # Component-only submodular + FFT update timing (kept explicitly separate from full streaming)
    b0 = np.full((1, 256), 1.0 / 256.0, dtype=np.float64)
    core_times = []
    for i in range(n_warm + n_frames):
        t0 = time.perf_counter()
        bp = _circular_diffuse(b0, np.array([3.5]))
        bf = 0.5 * bp + 0.5 * b0
        _ = submodular_greedy_cpu(bf, m_util, k=5)
        t1 = time.perf_counter()
        if i >= n_warm:
            core_times.append(1000.0 * (t1 - t0))
    c50, c95, c99 = np.percentile(core_times, [50.0, 95.0, 99.0])
    rows.append(dict(method="AC-Bayes Core Diffusion+Greedy (Component Only, CPU)", category="Internal Control", params_count=0, tree_nodes_count=0, state_memory_kb=round(kernel_state_bytes / 1024.0, 1), cpu_p50_ms=c50, cpu_p95_ms=c95, cpu_p99_ms=c99, gpu_p50_ms=np.nan))

    # Adapted Published Algorithms
    p_cov = np.diag([0.15, 0.20])
    f_mat = np.array([[1.0, 0.1], [0.0, 1.0]])
    ekf_times = []
    for i in range(n_warm + n_frames):
        t0 = time.perf_counter()
        p_cov = f_mat @ p_cov @ f_mat.T + 0.01 * np.eye(2)
        k_g = p_cov[:, 0] / (p_cov[0, 0] + 0.1)
        p_cov = (np.eye(2) - np.outer(k_g, np.array([1.0, 0.0]))) @ p_cov
        t1 = time.perf_counter()
        if i >= n_warm:
            ekf_times.append(1000.0 * (t1 - t0))
    e50, e95, e99 = np.percentile(ekf_times, [50.0, 95.0, 99.0])
    rows.append(dict(method="Circular EKF (Streaming, CPU)", category="Adapted Published Algorithm", params_count=6, tree_nodes_count=0, state_memory_kb=0.2, cpu_p50_ms=e50, cpu_p95_ms=e95, cpu_p99_ms=e99, gpu_p50_ms=np.nan))

    a_p = np.broadcast_to(10.0 * np.eye(10), (65, 10, 10)).copy()
    bv = np.zeros((65, 10))
    zv = np.ones(10)
    lin_times = []
    for i in range(n_warm + n_frames):
        t0 = time.perf_counter()
        rhs = np.concatenate([bv[:, :, None], np.broadcast_to(zv[None, :, None], (65, 10, 1))], axis=2)
        _ = np.linalg.solve(a_p, rhs)
        t1 = time.perf_counter()
        if i >= n_warm:
            lin_times.append(1000.0 * (t1 - t0))
    l50, l95, l99 = np.percentile(lin_times, [50.0, 95.0, 99.0])
    rows.append(dict(method="Contextual LinUCB (Streaming, CPU)", category="Adapted Published Algorithm", params_count=650, tree_nodes_count=0, state_memory_kb=round((65 * 10 * 10 * 8 + 65 * 10 * 8) / 1024.0, 1), cpu_p50_ms=l50, cpu_p95_ms=l95, cpu_p99_ms=l99, gpu_p50_ms=np.nan))

    # Locally Implemented Matched-Protocol Neural Baselines
    specs = [
        ("Angle-Rel. GRU", lambda dev: CausalBeamGRU(31, hidden=128).to(dev), lambda dev: (torch.zeros(1, 1, 31, device=dev),)),
        ("Angle-Rel. Transformer", lambda dev: CausalBeamTransformer(31, d_model=128).to(dev), lambda dev: (torch.zeros(1, 32, 31, device=dev),)),
        ("Vis-GRU (Rear RGB)", lambda dev: VisCausalBeamGRU(31, vis_dim=24, hidden=128).to(dev), lambda dev: (torch.zeros(1, 1, 31, device=dev), torch.zeros(1, 1, 3, 48, 48, dtype=torch.uint8, device=dev))),
        ("Vis360-GRU (Front+Rear RGB)", lambda dev: Vis360CausalBeamGRU(31, per_view_dim=16, hidden=128).to(dev), lambda dev: (torch.zeros(1, 1, 31, device=dev), torch.zeros(1, 1, 3, 48, 48, dtype=torch.uint8, device=dev), torch.zeros(1, 1, 3, 48, 48, dtype=torch.uint8, device=dev))),
    ]
    for label, mk_fn, in_fn in specs:
        m_cpu = mk_fn(torch.device("cpu")).eval()
        n_par = int(sum(p.numel() for p in m_cpu.parameters()))
        mem_kb = round(n_par * 4.0 / 1024.0, 1)
        x_c = in_fn(torch.device("cpu"))
        ct_list = []
        with torch.no_grad():
            for i in range(60):
                tc0 = time.perf_counter()
                _ = m_cpu(*x_c)
                tc1 = time.perf_counter()
                if i >= 10:
                    ct_list.append(1000.0 * (tc1 - tc0))
        nc50, nc95, nc99 = np.percentile(ct_list, [50.0, 95.0, 99.0])
        gpu_p50 = np.nan
        if torch.cuda.is_available():
            m_gpu = mk_fn(dev_gpu).eval()
            x_g = in_fn(dev_gpu)
            gt_list = []
            with torch.no_grad():
                for i in range(60):
                    torch.cuda.synchronize()
                    tg0 = time.perf_counter()
                    _ = m_gpu(*x_g)
                    torch.cuda.synchronize()
                    tg1 = time.perf_counter()
                    if i >= 10:
                        gt_list.append(1000.0 * (tg1 - tg0))
            gpu_p50 = float(np.median(gt_list))
        rows.append(dict(method=label, category="Local Matched-Protocol Neural Baseline", params_count=n_par, tree_nodes_count=0, state_memory_kb=mem_kb, cpu_p50_ms=nc50, cpu_p95_ms=nc95, cpu_p99_ms=nc99, gpu_p50_ms=gpu_p50))

    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rgb_audit = audit_rgb_timestamps(save_csv=True)
    print("\n=== RGB-to-RF Causal Timestamp Audit (Front rgb5 + Rear rgb6) ===")
    print(rgb_audit.round(3).to_string(index=False))

    train_data = {s: load_imm_scenario(s, "train") for s in SC}
    test_data = {s: load_imm_scenario(s, "test") for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}
    kernels = {
        s: fit_beam_kernel([train_data[i]["power"] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        for s in SC
    }

    # Precompute causal IMM features, GPS centers, and strictly delayed 48x48 front + rear RGB tensors
    train_feats, train_th, train_rfeats, train_cg, train_vf, train_vr = {}, {}, {}, {}, {}, {}
    test_b_gps, test_kap, test_sig, test_th, test_feats, test_rfeats, test_cg, test_vf, test_vr = (
        {}, {}, {}, {}, {}, {}, {}, {}, {}
    )
    for s in SC:
        _, tkap, _, tdist = compute_imm_features(train_data[s], sigma_gps=0.75, v_0=2.0, v_scale=0.35)
        _, tsig, tth = _gps_center_and_spread(train_data[s], tdist, tkap, regs[s])
        train_th[s] = tth
        train_feats[s] = _extract_gps_step_feats(train_data[s], tkap, tth)
        train_rfeats[s] = _extract_res_gps_feats(train_data[s], tkap, tsig, tth)
        train_cg[s] = _c_gps_from_theta(tth)
        train_vf[s] = load_causal_rgb_48(s, "train", train_data[s], view="front")
        train_vr[s] = load_causal_rgb_48(s, "train", train_data[s], view="rear")

        _, kap, _, dist_imm = compute_imm_features(test_data[s], sigma_gps=0.75, v_0=2.0, v_scale=0.35)
        bg, sig, th = _gps_center_and_spread(test_data[s], dist_imm, kap, regs[s])
        test_b_gps[s] = bg
        test_kap[s] = kap
        test_sig[s] = sig
        test_th[s] = th
        test_feats[s] = _extract_gps_step_feats(test_data[s], kap, th)
        test_rfeats[s] = _extract_res_gps_feats(test_data[s], kap, sig, th)
        test_cg[s] = _c_gps_from_theta(th)
        test_vf[s] = load_causal_rgb_48(s, "test", test_data[s], view="front")
        test_vr[s] = load_causal_rgb_48(s, "test", test_data[s], view="rear")

    rows = []
    sc_preds_for_challenge = {}
    for s in SC:
        d = test_data[s]
        p = d["power"]
        groups = [
            ("all", np.ones(len(p), dtype=bool)),
            ("slow", d["speed"] < 0.5),
            ("mid", (d["speed"] >= 0.5) & (d["speed"] < 3.0)),
            ("moving", d["speed"] >= 3.0),
            ("crossing", d["change"]),
        ]
        outputs = {}
        mor_sorted, mor_ordered = run_morais_official_baseline(s, train_data, d, return_ordered=True)
        outputs["morais_official_gps"] = mor_sorted

        for lag in LAGS:
            outputs[f"ekf_rf_gps{lag}"] = run_ekf_tracker(
                d, lag, defaults[s], test_th[s], test_kap[s], test_sig[s]
            )
            outputs[f"ucb_bandit{lag}"] = run_ucb_bandit(d, lag, defaults[s], test_b_gps[s])
            outputs[f"linucb_rf_gps{lag}"] = run_linucb_bandit(
                s, lag, train_data, train_rfeats, train_cg, d, test_rfeats[s], test_cg[s], defaults
            )
            outputs[f"gru_rf_gps{lag}"] = train_and_eval_gru(
                s, lag, train_data, train_feats, train_th, d, test_feats[s], defaults
            )
            outputs[f"res_gru_rf_gps{lag}"] = train_and_eval_res_gru(
                s, lag, train_data, train_rfeats, train_cg, d, test_rfeats[s], test_cg[s], defaults
            )
            outputs[f"trans_rf_gps{lag}"] = train_and_eval_res_transformer(
                s, lag, train_data, train_rfeats, train_cg, d, test_rfeats[s], test_cg[s], defaults
            )
            outputs[f"vis_gru_rf_gps{lag}"] = train_and_eval_vis_gru(
                s,
                lag,
                train_data,
                train_rfeats,
                train_vr,
                train_cg,
                d,
                test_rfeats[s],
                test_vr[s],
                test_cg[s],
                defaults,
            )
            outputs[f"vis360_gru_rf_gps{lag}"] = train_and_eval_vis360_gru(
                s,
                lag,
                train_data,
                train_rfeats,
                train_vf,
                train_vr,
                train_cg,
                d,
                test_rfeats[s],
                test_vf[s],
                test_vr[s],
                test_cg[s],
                defaults,
            )

        # Collect challenge predictions including Phase 1/2 references on identical scenario frames
        d_v8 = load_v8(s, "test")
        with np.load(V8_CACHE / f"test_{s}.npz") as f_v8:
            menu_raw_p = f_v8["menu_raw_0"]
            menu_cond_p = f_v8["menu_conditional_0"]
        _, kap_f, _, dist_f = compute_imm_features(d, sigma_gps=0.75, v_0=2.0, v_scale=0.35)
        menu_imm_p, b_gps_p, sig_p = build_gps_prior(d, dist_f, kap_f, regs[s])
        m_u_s = kernels[s][2]
        hyb1_p = track_v9(d_v8, 1, defaults[s], "hybrid", guide=menu_cond_p)
        fix1_p = track_v9(d_v8, 1, defaults[s], "fixed_mix", guide=menu_cond_p)
        b1_p, _ = imm_bayes_track(d, 1, defaults[s], m_u_s, b_gps_p, sig_p, menu_imm=menu_imm_p, c_lag=1.5, beta_gps=1.0, k=5, gate_mode="gauss")
        b1_r, _ = imm_bayes_track(d, 1, defaults[s], m_u_s, b_gps_p, sig_p, menu_imm=menu_imm_p, c_lag=1.5, beta_gps=1.0, k=5, gate_mode="bayes_resp")
        b5_p, _ = imm_bayes_track(d, 5, defaults[s], m_u_s, b_gps_p, sig_p, menu_imm=menu_imm_p, c_lag=1.5, beta_gps=1.0, k=5, gate_mode="gauss")
        b24_p, _ = imm_bayes_track(d, 24, defaults[s], m_u_s, b_gps_p, sig_p, menu_imm=menu_imm_p, c_lag=1.5, beta_gps=1.0, k=5, gate_mode="gauss")
        sc_preds_for_challenge[s] = {
            "morais_official_gps": (mor_sorted, mor_ordered[:, 0], "Official Published Benchmark"),
            "menu_raw": (menu_raw_p, None, "Internal Control"),
            "menu_conditional": (menu_cond_p, None, "Internal Control"),
            "imm_menu_gps": (menu_imm_p, None, "Internal Control"),
            "ekf_rf_gps1": (outputs["ekf_rf_gps1"], None, "Adapted Published Algorithm"),
            "linucb_rf_gps1": (outputs["linucb_rf_gps1"], None, "Adapted Published Algorithm"),
            "res_gru_rf_gps1": (outputs["res_gru_rf_gps1"], None, "Local Matched-Protocol Neural Baseline"),
            "trans_rf_gps1": (outputs["trans_rf_gps1"], None, "Local Matched-Protocol Neural Baseline"),
            "vis_gru_rf_gps1": (outputs["vis_gru_rf_gps1"], None, "Local Matched-Protocol Neural Baseline"),
            "vis360_gru_rf_gps1": (outputs["vis360_gru_rf_gps1"], None, "Local Matched-Protocol Neural Baseline"),
            "menu_fixed_mix1": (fix1_p, None, "Internal Control"),
            "menu_hybrid1": (hyb1_p, None, "Internal Control"),
            "imm_bayes_resp1": (b1_r, None, "Proposed Closed-Loop Tracker"),
            "imm_bayes1": (b1_p, None, "Proposed Closed-Loop Tracker"),
            "imm_bayes5": (b5_p, None, "Proposed Closed-Loop Tracker"),
            "imm_bayes24": (b24_p, None, "Proposed Closed-Loop Tracker"),
        }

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
        print(f"Scenario {s} external baselines complete.", flush=True)

    ext_blocks = pd.DataFrame(rows)
    _, ext_avg = summarize(ext_blocks)
    p2_blocks = pd.read_csv(OUT / "test_blocks.csv")
    combined = pd.concat([p2_blocks, ext_blocks], ignore_index=True)
    ext_paired = paired_external_bootstrap(combined)
    ch_df = compute_official_challenge_metrics(sc_preds_for_challenge, test_data)
    comp_df = benchmark_complexity_profile(test_data[36], kernels[36], regs[36], defaults[36])

    ext_blocks.to_csv(OUT / "external_blocks.csv", index=False)
    ext_avg.to_csv(OUT / "external_baselines.csv")
    ext_paired.to_csv(OUT / "external_paired.csv", index=False)
    ch_df.to_csv(OUT / "official_challenge_metrics.csv", index=False)
    comp_df.to_csv(OUT / "complexity_profile.csv", index=False)

    show = [
        "morais_official_gps",
        "ekf_rf_gps1",
        "linucb_rf_gps1",
        "ucb_bandit1",
        "gru_rf_gps1",
        "res_gru_rf_gps1",
        "trans_rf_gps1",
        "vis_gru_rf_gps1",
        "vis360_gru_rf_gps1",
        "ekf_rf_gps5",
        "linucb_rf_gps5",
        "ucb_bandit5",
        "gru_rf_gps5",
        "res_gru_rf_gps5",
        "trans_rf_gps5",
        "vis_gru_rf_gps5",
        "vis360_gru_rf_gps5",
        "ekf_rf_gps24",
        "linucb_rf_gps24",
        "ucb_bandit24",
        "gru_rf_gps24",
        "res_gru_rf_gps24",
        "trans_rf_gps24",
        "vis_gru_rf_gps24",
        "vis360_gru_rf_gps24",
    ]
    groups = ["all", "slow", "mid", "moving", "crossing"]
    hit = ext_avg["hit"].unstack(0).reindex(index=show, columns=groups)
    loss = ext_avg["loss"].unstack(0).reindex(index=show, columns=groups)
    tbl = pd.DataFrame(index=show)
    for g in groups:
        tbl[f"{g}_cov%"] = hit[g].round(2)
        tbl[f"{g}_loss_dB"] = loss[g].round(3)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n=== External Baselines (DeepSense-V2V Test) ===")
    print(tbl.to_string())
    print("\n=== Official Challenge Metrics (Equal-Scenario Mean) ===")
    print(ch_df.round(3).to_string(index=False))
    print("\n=== Complexity & Latency Profile ===")
    print(comp_df.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
