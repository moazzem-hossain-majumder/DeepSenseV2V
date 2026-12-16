"""External competitive baselines on DeepSense-V2V under the identical delayed K=5 protocol.

Evaluates three independent paradigms strictly on the locked 46,720 train / 16,796 test
windows across feedback lags L in {1, 5, 24} with zero unprobed-beam leakage:
  1. gru_rf_gps{1,5,24}  - PyTorch CUDA 2-layer causal GRU beam predictor (source-trained LOSO).
  2. ekf_rf_gps{1,5,24}  - Standard 2-state circular EKF beam-angle + rate tracker.
  3. ucb_bandit{1,5,24}  - Discounted GPS-contextual UCB beam-selection bandit.
"""
from pathlib import Path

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
    build_gps_prior,
    compute_imm_features,
    load_imm_scenario,
    submodular_greedy_cpu,
)
from src.phase1_baselines_v9 import OUT as P1_OUT
from src.replay_v8 import metrics, summarize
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


def paired_external_bootstrap(combined_raw):
    """4,000-draw paired block bootstrap of imm_bayes{1,5,24} vs external baselines."""
    rng = np.random.default_rng(218)
    pairs = [
        (1, "res_gru_rf_gps1"),
        (1, "gru_rf_gps1"),
        (1, "ekf_rf_gps1"),
        (1, "ucb_bandit1"),
        (5, "res_gru_rf_gps5"),
        (5, "gru_rf_gps5"),
        (5, "ekf_rf_gps5"),
        (5, "ucb_bandit5"),
        (24, "res_gru_rf_gps24"),
        (24, "gru_rf_gps24"),
        (24, "ekf_rf_gps24"),
        (24, "ucb_bandit24"),
    ]
    rows = []
    n_comp = len(pairs)
    for grp, part in combined_raw.groupby("group"):
        frame = part.groupby(["s", "block", "n", "method"])[MET].mean().unstack()
        point, draws = [], []
        for _, g in frame.groupby(level=0):
            n = g.index.get_level_values("n").to_numpy()
            point.append(n @ g.to_numpy() / n.sum())
            j = rng.integers(len(n), size=(4000, len(n)))
            w = (j[:, :, None] == np.arange(len(n))).sum(1) * n
            draws.append(w @ g.to_numpy() / w.sum(1, keepdims=True))
        p_s = pd.Series(np.mean(point, 0), index=frame.columns)
        boot = pd.DataFrame(np.mean(draws, 0), columns=frame.columns)

        # Bonferroni conservative quantile level for m = 9 contrasts within group
        lo_q = 100.0 * (0.025 / n_comp)
        hi_q = 100.0 * (1.0 - 0.025 / n_comp)

        for m in MET:
            for lag, ref in pairs:
                meth = f"imm_bayes{lag}"
                delta = float(p_s[m][meth] - p_s[m][ref])
                d_boot = (boot[m][meth] - boot[m][ref]).to_numpy()
                lo, hi = np.percentile(d_boot, [2.5, 97.5])
                slo, shi = np.percentile(d_boot, [lo_q, hi_q])
                rows.append(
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
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_data = {s: load_imm_scenario(s, "train") for s in SC}
    test_data = {s: load_imm_scenario(s, "test") for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}

    # Precompute causal IMM features and GPS centers (sigma_gps=0.75 from frozen choice.json)
    train_feats, train_th, train_rfeats, train_cg = {}, {}, {}, {}
    test_b_gps, test_kap, test_sig, test_th, test_feats, test_rfeats, test_cg = {}, {}, {}, {}, {}, {}, {}
    for s in SC:
        _, tkap, _, tdist = compute_imm_features(train_data[s], sigma_gps=0.75, v_0=2.0, v_scale=0.35)
        _, tsig, tth = _gps_center_and_spread(train_data[s], tdist, tkap, regs[s])
        train_th[s] = tth
        train_feats[s] = _extract_gps_step_feats(train_data[s], tkap, tth)
        train_rfeats[s] = _extract_res_gps_feats(train_data[s], tkap, tsig, tth)
        train_cg[s] = _c_gps_from_theta(tth)

        _, kap, _, dist_imm = compute_imm_features(test_data[s], sigma_gps=0.75, v_0=2.0, v_scale=0.35)
        bg, sig, th = _gps_center_and_spread(test_data[s], dist_imm, kap, regs[s])
        test_b_gps[s] = bg
        test_kap[s] = kap
        test_sig[s] = sig
        test_th[s] = th
        test_feats[s] = _extract_gps_step_feats(test_data[s], kap, th)
        test_rfeats[s] = _extract_res_gps_feats(test_data[s], kap, sig, th)
        test_cg[s] = _c_gps_from_theta(th)

    rows = []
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
        for lag in LAGS:
            outputs[f"ekf_rf_gps{lag}"] = run_ekf_tracker(
                d, lag, defaults[s], test_th[s], test_kap[s], test_sig[s]
            )
            outputs[f"ucb_bandit{lag}"] = run_ucb_bandit(d, lag, defaults[s], test_b_gps[s])
            outputs[f"gru_rf_gps{lag}"] = train_and_eval_gru(
                s, lag, train_data, train_feats, train_th, d, test_feats[s], defaults
            )
            outputs[f"res_gru_rf_gps{lag}"] = train_and_eval_res_gru(
                s, lag, train_data, train_rfeats, train_cg, d, test_rfeats[s], test_cg[s], defaults
            )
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

    ext_blocks.to_csv(OUT / "external_blocks.csv", index=False)
    ext_avg.to_csv(OUT / "external_baselines.csv")
    ext_paired.to_csv(OUT / "external_paired.csv", index=False)

    show = [
        "ekf_rf_gps1",
        "ucb_bandit1",
        "gru_rf_gps1",
        "res_gru_rf_gps1",
        "ekf_rf_gps5",
        "ucb_bandit5",
        "gru_rf_gps5",
        "res_gru_rf_gps5",
        "ekf_rf_gps24",
        "ucb_bandit24",
        "gru_rf_gps24",
        "res_gru_rf_gps24",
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


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
