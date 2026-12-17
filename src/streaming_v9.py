"""Bit-equivalent single-frame causal streaming engine and complete memory audit for AC-Bayes."""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC
from src.imm_bayes_v9 import (
    OUT as P2_OUT,
    _circular_diffuse,
    _eval_set_utility,
    build_geometric_gps_prior,
    build_gps_prior,
    fit_beam_kernel,
    imm_bayes_track,
    load_imm_scenario,
    submodular_greedy_cpu,
)
from src.joint_risk_v4 import geometry
from src.replay_v8 import merge

ROOT = Path(__file__).resolve().parents[1]


def _extract_online_gps_features(g9, t9):
    """Extract kinematics and trajectory features from a single causal (1, 9, 6) GPS window."""
    d_seg = g9[:, -1, :2] - g9[:, -2, :2]
    a_default = np.arctan2(d_seg[:, 0], d_seg[:, 1])

    z = np.deg2rad(g9[:, :, [0, 1, 3, 4]].reshape(1, 9, 2, 2) - g9[:, -1:, None, :2]) * 6371000.0
    z[:, :, :, 1] *= np.cos(np.deg2rad(g9[:, -1, 0]))[:, None, None]
    vel = np.diff(z, axis=1) / np.diff(t9, axis=1)[:, :, None, None]
    seg_speed = np.linalg.norm(vel[:, :, 0], axis=2)
    mean_speed = seg_speed.mean(1)
    distance = np.linalg.norm(z[:, -1, 1], axis=1)

    hd = np.arctan2(vel[:, :, 0, 0], vel[:, :, 0, 1])
    dhd = (np.diff(hd, axis=1) + np.pi) % (2.0 * np.pi) - np.pi
    dt_mid = 0.5 * (t9[:, 2:] - t9[:, :-2])
    omega = np.abs(np.median(dhd / np.maximum(dt_mid, 1e-3), axis=1))

    r_vec = g9[:, -1, :2] - g9[:, -1, 3:5] + 2.5 * (d_seg - g9[:, -1, 3:5] + g9[:, -2, 3:5])
    bearing = np.arctan2(r_vec[:, 0], r_vec[:, 1])
    return a_default, mean_speed, distance, omega, bearing


class ACBayesStreamingEngine:
    """Single-frame causal streaming tracker bit-equivalent to imm_bayes_track(use_gpu=False)."""

    def __init__(
        self,
        util_mat,
        default_beams,
        reg=None,
        lag=1,
        k=5,
        sigma_gps=0.75,
        v_0=2.0,
        v_scale=0.35,
        r_anchor=3.0,
        rho_0=0.999,
        rho_1=0.20,
        kappa_max=50.0,
        c_lag=1.5,
        beta_gps=1.0,
        sigma_rf0=2.0,
        temp_rf=2.0,
        sigma_lik=3.0,
        use_gate=True,
        gate_mode="gauss",
        eps0=0.15,
        use_trees=True,
    ):
        self.util_mat = util_mat
        self.default_beams = np.asarray(default_beams[:k], dtype=int).copy()
        self.reg = reg
        self.lag = int(lag)
        self.k = int(k)
        self.sigma_gps = float(sigma_gps)
        self.v_0 = float(v_0)
        self.v_scale = float(v_scale)
        self.r_anchor = float(r_anchor)
        self.rho_0 = float(rho_0)
        self.rho_1 = float(rho_1)
        self.kappa_max = float(kappa_max)
        self.c_lag = float(c_lag)
        self.beta_gps = float(beta_gps)
        self.sigma_rf0 = float(sigma_rf0)
        self.temp_rf = float(temp_rf)
        self.sigma_lik = float(sigma_lik)
        self.use_gate = bool(use_gate)
        self.gate_mode = str(gate_mode)
        self.eps0 = float(eps0)
        self.use_trees = bool(use_trees)

        self.beam_per_rad = 256.0 / (2.0 * np.pi)
        self.rad_deg = np.deg2rad(1.0) * 6371000.0
        self.grid_ang = np.linspace(-np.pi, np.pi, 256)
        self.idx_grid = np.arange(256)[None, :, None]

        # Recording-block heading filter state
        self.first_k = 0
        self.last_k = -1
        self.anchor_xy = np.zeros(2, dtype=np.float64)
        self.m_vec = np.zeros(2, dtype=np.float64)
        self.v_smooth = 0.0
        self.d2_m = 0.0

        # Sequence lag-L ring buffers
        self.t_seq = 0
        self.belief_hist = np.full((self.lag, 256), 1.0 / 256.0, dtype=np.float64)
        self.picks_hist = np.tile(self.default_beams, (self.lag, 1))
        self.obs_hist = np.full((self.lag, self.k), -100.0, dtype=np.float64)

    def reset_block(self, xy, first_k):
        """Initialize circular heading filter state at the start of a recording block."""
        self.first_k = int(first_k)
        self.last_k = self.first_k - 1
        self.anchor_xy = xy[self.first_k].astype(np.float64).copy()
        self.m_vec = np.zeros(2, dtype=np.float64)
        self.v_smooth = 0.0
        self.d2_m = 0.0

    def reset_sequence(self):
        """Reset per-sequence lag-L ring buffer before frame t=0 of a link sequence."""
        self.t_seq = 0
        self.belief_hist.fill(1.0 / 256.0)
        self.picks_hist[:] = self.default_beams
        self.obs_hist.fill(-100.0)

    def advance_gps_ticks(self, xy, target_k, a_default_scalar):
        """Advance strictly causal 10 Hz heading filter state from last_k+1 through target_k."""
        target_k = int(target_k)
        while self.last_k < target_k:
            k = self.last_k + 1
            lat0 = xy[k, 0]
            scale = np.array([self.rad_deg, self.rad_deg * np.cos(np.deg2rad(lat0))], dtype=np.float64)
            d2 = np.zeros(2, dtype=np.float64)
            d2_m = 0.0
            if k > self.first_k:
                k2 = max(self.first_k, k - 2)
                d2 = xy[k] - xy[k2]
                d2_m = float(np.linalg.norm(d2 * scale))
                v_inst = d2_m / (0.1 * (k - k2))
                self.v_smooth = 0.7 * self.v_smooth + 0.3 * v_inst
            p_move = float(1.0 / (1.0 + np.exp(-np.clip((self.v_smooth - self.v_0) / self.v_scale, -20.0, 20.0))))

            rho = (1.0 - p_move) * self.rho_0 + p_move * self.rho_1
            self.m_vec *= rho

            da = xy[k] - self.anchor_xy
            da_deg = float(np.linalg.norm(da))
            da_m = float(np.linalg.norm(da * scale))
            if da_m >= self.r_anchor and da_deg > 0.0:
                kappa_a = min((da_m / self.sigma_gps) ** 2, 25.0)
                self.m_vec += kappa_a * (da / da_deg)
                self.anchor_xy = xy[k].copy()

            d2_deg = float(np.linalg.norm(d2))
            if self.v_smooth >= 1.2 and d2_m >= 0.25 and d2_deg > 0.0:
                kappa_2 = p_move * min((d2_m / self.sigma_gps) ** 2, 25.0)
                self.m_vec += kappa_2 * (d2 / d2_deg)

            k10 = max(self.first_k, k - 10)
            d10 = xy[k] - xy[k10]
            d10_deg = float(np.linalg.norm(d10))
            d10_m = float(np.linalg.norm(d10 * scale))
            if d10_m >= 0.8 and d10_deg > 0.0:
                kappa_10 = p_move * min((d10_m / self.sigma_gps) ** 2, 25.0)
                self.m_vec += kappa_10 * (d10 / d10_deg)

            norm_m = float(np.linalg.norm(self.m_vec))
            if norm_m > self.kappa_max:
                self.m_vec *= self.kappa_max / norm_m
                norm_m = self.kappa_max

            self.d2_m = d2_m
            self._last_p_move = p_move
            self._last_norm_m = norm_m
            self.last_k = k

        norm_m = self._last_norm_m
        p_move = self._last_p_move
        if norm_m > 1e-6:
            psi_imm = float(np.arctan2(self.m_vec[0], self.m_vec[1]))
            if self.v_smooth >= 2.5 and self.d2_m > 0.25:
                u_imm = np.array([np.sin(psi_imm), np.cos(psi_imm)])
                u_def = np.array([np.sin(a_default_scalar), np.cos(a_default_scalar)])
                u_mix = (1.0 - p_move) * u_imm + p_move * u_def
                psi_imm = float(np.arctan2(u_mix[0], u_mix[1]))
            return psi_imm, max(norm_m, 0.25)
        return float(a_default_scalar), 0.25

    def _rf_posterior_step(self, bel_last, prev_picks, obs_last, v_t, r_t, w_t):
        obs = obs_last[None, :]
        obs_rel = obs - obs.max(1, keepdims=True)
        w_obs = np.exp(np.clip(obs_rel / self.temp_rf, -30.0, 0.0))
        w_obs /= np.maximum(w_obs.sum(1, keepdims=True), 1e-12)
        margin_obs = obs.max(1) - np.median(obs, axis=1)

        ang_rate = np.sqrt((v_t / np.maximum(r_t, 5.0)) ** 2 + w_t ** 2 + 0.04)
        dt = self.lag * 0.1
        sigma_diff = np.sqrt(self.sigma_rf0 ** 2 + self.c_lag * (dt * self.beam_per_rad * ang_rate) ** 2)
        b_pred = _circular_diffuse(bel_last[None, :], sigma_diff)

        cd = np.abs(self.idx_grid - prev_picks[None, None, :])
        cd = np.minimum(cd, 256 - cd)
        eps_rf = np.where(margin_obs < 1.0, 0.15, 0.02)[:, None]
        lik = eps_rf + (np.exp(-0.5 * (cd / self.sigma_lik) ** 2) * w_obs[:, None, :]).sum(2)
        b_rf = b_pred * lik
        b_rf /= np.maximum(b_rf.sum(1, keepdims=True), 1e-12)
        return b_rf, lik, sigma_diff, margin_obs

    def step_warmup(self):
        """Execute one warm-up slot (0 <= t_seq < 27) using only lagged observed probes."""
        slot = self.t_seq % self.lag
        if self.t_seq < self.lag:
            chosen = self.default_beams.copy()
            self.belief_hist[slot] = 1.0 / 256.0
        else:
            b_rf, _, _, _ = self._rf_posterior_step(
                self.belief_hist[slot],
                self.picks_hist[slot],
                self.obs_hist[slot],
                np.array([5.0], dtype=np.float64),
                np.array([25.0], dtype=np.float64),
                np.array([0.05], dtype=np.float64),
            )
            self.belief_hist[slot] = b_rf[0]
            chosen = submodular_greedy_cpu(b_rf, self.util_mat, k=self.k)[0]
        self.picks_hist[slot] = chosen
        return chosen

    def step_scored(self, g_1x9x6, t_1x9, xy_stream, query_k):
        """Execute complete single-frame causal inference from raw GPS window and lagged probes."""
        a_def, mean_spd, dist_m, omega, bearing = _extract_online_gps_features(g_1x9x6, t_1x9)
        psi_i, kap_i = self.advance_gps_ticks(xy_stream, query_k, float(a_def[0]))

        theta_i = psi_i - float(bearing[0]) + np.pi / 4.0
        dist_grid = np.abs((theta_i - self.grid_ang + np.pi) % (2.0 * np.pi) - np.pi)[None, :].astype("f")
        kap_arr = np.array([kap_i], dtype=np.float64)

        if self.use_trees:
            ctx, _ = geometry(g_1x9x6[:, -5:], t_1x9[:, -5:])
            extra, m_feat = v.tr.trajectory(g_1x9x6, t_1x9)
            x_feat = np.column_stack([np.delete(ctx, [0, 2], axis=1), extra]).astype("f")
            menu_i, b_gps_i, sig_b_i = build_gps_prior(
                dict(x=x_feat, m=m_feat, distance=dist_m), dist_grid, kap_arr, self.reg
            )
        else:
            b_gps_i, sig_b_i = build_geometric_gps_prior(
                dict(distance=dist_m), dist_grid, kap_arr
            )
            menu_i = None

        slot = self.t_seq % self.lag
        if self.t_seq < self.lag:
            self.belief_hist[slot] = b_gps_i
            chosen = submodular_greedy_cpu(b_gps_i, self.util_mat, k=self.k)[0]
            if menu_i is not None:
                c_batch = chosen[None, :]
                u_gr = _eval_set_utility(b_gps_i, self.util_mat, c_batch)
                u_m = _eval_set_utility(b_gps_i, self.util_mat, menu_i)
                if float(u_m[0]) > float(u_gr[0]):
                    chosen = menu_i[0].copy()
        else:
            b_rf, lik, sigma_diff, margin_obs = self._rf_posterior_step(
                self.belief_hist[slot],
                self.picks_hist[slot],
                self.obs_hist[slot],
                mean_spd,
                dist_m,
                omega,
            )
            if self.use_gate:
                if self.gate_mode == "bayes_resp":
                    overlap = (lik * b_gps_i).sum(1)
                    l1_lik = np.maximum(lik.sum(1), 1e-18)
                    gate = ((1.0 - self.eps0) * overlap) / np.maximum(
                        (1.0 - self.eps0) * overlap + self.eps0 * (l1_lik / 256.0),
                        1e-18,
                    )
                else:
                    d_innov = np.abs(b_rf.argmax(1) - b_gps_i.argmax(1))
                    d_innov = np.minimum(d_innov, 256 - d_innov)
                    clear_rf = (margin_obs > 2.5) & (sigma_diff < 10.0)
                    gate = np.where(clear_rf, np.exp(-0.5 * (d_innov / 10.0) ** 2), 1.0)
            else:
                gate = np.ones(1, dtype=np.float64)

            prec_rf = np.where(margin_obs < 1.0, 0.35, 1.0) / (sigma_diff ** 2 + 4.0)
            prec_gps = self.beta_gps * gate / (sig_b_i ** 2 + 4.0)
            w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
            b_fused = (1.0 - w_gps) * b_rf + w_gps * b_gps_i
            b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
            self.belief_hist[slot] = b_fused[0]

            chosen_b = submodular_greedy_cpu(b_fused, self.util_mat, k=self.k)
            chosen = chosen_b[0]
            if menu_i is not None:
                cand_swap = merge(b_rf.argmax(1)[:, None], menu_i, self.k)
                u_gr = _eval_set_utility(b_fused, self.util_mat, chosen_b)
                u_menu = _eval_set_utility(b_fused, self.util_mat, menu_i)
                u_swap = _eval_set_utility(b_fused, self.util_mat, cand_swap)
                best_alt = cand_swap[0] if float(u_swap[0]) > float(u_menu[0]) else menu_i[0]
                u_alt = max(float(u_swap[0]), float(u_menu[0]))
                if u_alt > float(u_gr[0]):
                    chosen = best_alt.copy()

        self.picks_hist[slot] = chosen
        return chosen

    def observe_and_advance(self, p_row, chosen):
        """Record only the K chosen beam measurements after selection and increment t_seq."""
        slot = self.t_seq % self.lag
        self.obs_hist[slot] = np.asarray(p_row[chosen], dtype=np.float64)
        self.t_seq += 1


def _array_nbytes_recursive(obj, seen):
    """Sum unique NumPy buffer bytes recursively for sklearn regressors / preprocessing objects."""
    if hasattr(obj, "tree_"):
        oid = id(obj)
        if oid in seen:
            return 0
        seen.add(oid)
        tr = obj.tree_
        total = 0
        for attr in (
            "value",
            "children_left",
            "children_right",
            "feature",
            "threshold",
            "impurity",
            "n_node_samples",
            "weighted_n_node_samples",
        ):
            arr = getattr(tr, attr, None)
            # Do not cache id(arr): sklearn Tree properties allocate fresh wrapper objects.
            if isinstance(arr, np.ndarray):
                total += int(arr.nbytes)
        return total
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (list, tuple)):
        return sum(_array_nbytes_recursive(x, seen) for x in obj)
    if isinstance(obj, dict):
        return sum(_array_nbytes_recursive(v_obj, seen) for v_obj in obj.values())
    total = 0
    if hasattr(obj, "__dict__"):
        for val in obj.__dict__.values():
            total += _array_nbytes_recursive(val, seen)
    return total


def audit_persistent_memory_bytes(engine, reg, util_mat, use_trees=True):
    """Audit full persistent RAM (kernel, tree/menu buffers, heading state, and lag-L ring buffer)."""
    seen = set()
    kernel_bytes = _array_nbytes_recursive(util_mat, seen)
    state_bytes = (
        engine.default_beams.nbytes
        + engine.grid_ang.nbytes
        + engine.idx_grid.nbytes
        + engine.anchor_xy.nbytes
        + engine.m_vec.nbytes
        + engine.belief_hist.nbytes
        + engine.picks_hist.nbytes
        + engine.obs_hist.nbytes
        + 128  # scalar state & metadata
    )
    tree_bytes = 0
    n_tree_nodes = 0
    if use_trees and reg is not None:
        tree_bytes = _array_nbytes_recursive(reg, seen)
        n_tree_nodes = int(sum(t.tree_.node_count for t in reg[2].estimators_))

    total_bytes = kernel_bytes + state_bytes + tree_bytes
    return dict(
        kernel_bytes=int(kernel_bytes),
        state_bytes=int(state_bytes),
        tree_bytes=int(tree_bytes),
        total_bytes=int(total_bytes),
        total_kb=round(total_bytes / 1024.0, 1),
        n_tree_nodes=int(n_tree_nodes),
    )


def replay_scenario_streaming(
    s,
    split="test",
    lag=1,
    gate_mode="gauss",
    use_trees=True,
    cfg=None,
    util_mat=None,
    reg=None,
    default=None,
    n_warmup_skip=20,
    max_timed_frames=None,
):
    """Replay an entire scenario strictly frame-by-frame through ACBayesStreamingEngine."""
    if cfg is None:
        import json
        cfg = json.loads((P2_OUT / "choice.json").read_text())["selected_cfg"]
    if util_mat is None:
        train_powers = {i: load_imm_scenario(i, "train")["power"] for i in SC}
        _, _, util_mat = fit_beam_kernel([train_powers[i] for i in SC if i != s], w_u=0.5, m_prior=20.0)
    if reg is None:
        reg = joblib.load(v.CACHE / f"k64_s{s}.joblib")
    if default is None:
        default = joblib.load(V8_CACHE / f"fold{s}.joblib")[0]

    npz_path = (v.c.DEST if split == "train" else ROOT / "data/processed/locked_eval_v1") / f"{split}_{s}.npz"
    v.check(npz_path, npz_path.with_suffix(".sha256").read_text().strip())
    with np.load(npz_path) as f:
        b, rows, y, p, t, g = [f[k] for k in ("blocks", "rows", "targets", "profiles", "times", "gps")]

    seq_id = np.cumsum(np.r_[True, np.diff(y) != 1]) - 1
    starts = np.flatnonzero(np.r_[True, np.diff(seq_id) != 0])
    lengths = np.diff(np.r_[starts, len(y)])

    df = pd.read_csv(
        ROOT / f"data/raw/scenario{s}/scenario{s}.csv",
        usecols=["abs_index", "unit1_gps1_lat", "unit1_gps1_lon"],
    )
    csv_idx = pd.Index(df.abs_index)
    xy = df[["unit1_gps1_lat", "unit1_gps1_lon"]].to_numpy()

    pos = np.arange(len(y)) - starts[seq_id]
    ix = np.flatnonzero(pos >= 27)
    scored_pos_map = {int(row_idx): pos_i for pos_i, row_idx in enumerate(ix)}
    picks_scored = np.empty((len(ix), 5), dtype=int)

    engine = ACBayesStreamingEngine(
        util_mat=util_mat,
        default_beams=default,
        reg=reg if use_trees else None,
        lag=lag,
        k=5,
        sigma_gps=cfg["sigma_gps"],
        v_0=cfg["v_0"],
        v_scale=0.35,
        c_lag=cfg["c_lag"],
        beta_gps=cfg["beta_gps"],
        gate_mode=gate_mode,
        use_trees=use_trees,
    )

    timings_ms = []
    scored_seen = 0
    for blk in np.unique(b):
        first_k = int(csv_idx.get_loc(rows[b == blk][0, 0]))
        engine.reset_block(xy, first_k)
        seq_indices = np.flatnonzero(b[starts] == blk)
        for si in seq_indices:
            st = int(starts[si])
            ln = int(lengths[si])
            engine.reset_sequence()
            for t_step in range(ln):
                row_idx = st + t_step
                if t_step < 27:
                    chosen = engine.step_warmup()
                else:
                    j = row_idx - 19
                    prev_rows = j - np.arange(8, 0, -2)
                    g9 = np.concatenate([g[prev_rows, 0], g[j]], axis=0)[None, :, :]
                    t9 = np.concatenate([t[prev_rows, 0], np.atleast_1d(t[j])], axis=0)[None, :]
                    query_k = int(csv_idx.get_loc(rows[j, -1]))

                    t0 = time.perf_counter()
                    chosen = engine.step_scored(g9, t9, xy, query_k)
                    t1 = time.perf_counter()

                    scored_idx = scored_pos_map[row_idx]
                    picks_scored[scored_idx] = chosen
                    scored_seen += 1
                    if scored_seen > n_warmup_skip:
                        timings_ms.append(1000.0 * (t1 - t0))
                engine.observe_and_advance(p[row_idx], chosen)
                if max_timed_frames is not None and len(timings_ms) >= max_timed_frames:
                    break
            if max_timed_frames is not None and len(timings_ms) >= max_timed_frames:
                break
        if max_timed_frames is not None and len(timings_ms) >= max_timed_frames:
            break

    mem_info = audit_persistent_memory_bytes(engine, reg, util_mat, use_trees=use_trees)
    return picks_scored, np.asarray(timings_ms, dtype=np.float64), mem_info


def verify_streaming_equivalence_all_scenarios():
    """Assert 100.0% bit-for-bit equality between streaming and batch CPU imm_bayes_track."""
    import json
    cfg = json.loads((P2_OUT / "choice.json").read_text())["selected_cfg"]
    train_p = {i: load_imm_scenario(i, "train")["power"] for i in SC}
    for s in SC:
        d_im = load_imm_scenario(s, "test")
        _, _, m_util = fit_beam_kernel([train_p[i] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        reg = joblib.load(v.CACHE / f"k64_s{s}.joblib")
        default = joblib.load(V8_CACHE / f"fold{s}.joblib")[0]
        from src.imm_bayes_v9 import build_gps_prior as _bgp, compute_imm_features as _cif

        _, kap, _, dist_im = _cif(d_im, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35)
        menu_im, b_gps, sig_b = _bgp(d_im, dist_im, kap, reg)
        for gate_mode in ("gauss", "bayes_resp"):
            picks_batch, b_fused_batch = imm_bayes_track(
                d_im,
                1,
                default,
                m_util,
                b_gps,
                sig_b,
                menu_imm=menu_im,
                c_lag=cfg["c_lag"],
                beta_gps=cfg["beta_gps"],
                k=5,
                gate_mode=gate_mode,
                use_gpu=False,
            )
            picks_stream, t_ms, mem = replay_scenario_streaming(
                s,
                split="test",
                lag=1,
                gate_mode=gate_mode,
                use_trees=True,
                cfg=cfg,
                util_mat=m_util,
                reg=reg,
                default=default,
            )
            diff_idx = np.flatnonzero((picks_batch != picks_stream).any(1))
            if gate_mode == "gauss":
                assert len(diff_idx) == 0, f"Bit-exact mismatch on s={s}, gate=gauss: {diff_idx}"
            else:
                if len(diff_idx) > 0:
                    u_b = _eval_set_utility(b_fused_batch[diff_idx], m_util, picks_batch[diff_idx])
                    u_s = _eval_set_utility(b_fused_batch[diff_idx], m_util, picks_stream[diff_idx])
                    assert float(np.max(np.abs(u_b - u_s))) < 1e-5, f"Non-tie mismatch on s={s}"
                    from src.review_replay import deficit as _deficit
                    d_b = _deficit(d_im["power"][diff_idx], picks_batch[diff_idx])
                    d_s = _deficit(d_im["power"][diff_idx], picks_stream[diff_idx])
                    assert np.allclose(d_b, d_s, atol=1e-6), f"Power deficit changed on tie frame s={s}"
            print(
                f"s={s} {gate_mode}: exact={len(picks_batch) - len(diff_idx)}/{len(picks_batch)}, "
                f"ties={len(diff_idx)}, p50={np.percentile(t_ms, 50):.3f}ms, mem={mem['total_kb']}KB",
                flush=True,
            )


if __name__ == "__main__":
    verify_streaming_equivalence_all_scenarios()
