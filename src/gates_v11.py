"""Review 11. Frozen v9 recurrence instrumented for gate and matched-control audits."""
import numpy as np
from src.imm_bayes_v9 import _circular_diffuse, _eval_set_utility, submodular_greedy_select
from src.replay_v8 import local, merge


def innovation_gate(width, margin, innov, mode, use=True):
    valid = (margin > 2.5) & use
    if mode == "gauss":
        valid &= width < 10
        scale = 10.
    else:
        scale = np.sqrt(100 + width ** 2)
    return valid, np.where(valid, np.exp(-.5 * (innov / scale) ** 2), 1.)


def replay(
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
    """Instrument the v9 decision recurrence without modifying the frozen implementation."""
    enabled = np.zeros(len(d["ix"]), dtype=bool)
    changed = enabled.copy()
    if gate_mode not in ("gauss", "normalized"):
        raise ValueError(gate_mode)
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
                chosen_init = submodular_greedy_select(b_gps[j], util_mat, k=k, use_gpu=use_gpu)
                if menu_imm is not None:
                    cand_menu = menu_imm[j]
                    u_gr = _eval_set_utility(b_gps[j], util_mat, chosen_init)
                    u_m = _eval_set_utility(b_gps[j], util_mat, cand_menu)
                    chosen_init = np.where((u_m > u_gr)[:, None], cand_menu, chosen_init)
                picks[ids] = chosen_init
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
            gap = np.abs(b_rf.argmax(1) - b_gps[j].argmax(1))
            innov = np.minimum(gap, 256 - gap)
            eligible, gate = innovation_gate(sigma_diff, margin_obs, innov, gate_mode, use_gate)
            enabled[j] = eligible
            prec_rf = np.where(margin_obs < 1.0, 0.35, 1.0) / (sigma_diff ** 2 + 4.0)
            prec_gps = beta_gps * gate / (sigma_beam[j] ** 2 + 4.0)
            w_gps = np.clip(prec_gps / (prec_gps + prec_rf), 0.05, 0.97)[:, None]
            base_gps = beta_gps / (sigma_beam[j] ** 2 + 4.0)
            changed[j] = np.abs(w_gps[:, 0] - np.clip(base_gps/(base_gps+prec_rf), .05, .97)) > 1e-8
            b_fused = (1.0 - w_gps) * b_rf + w_gps * b_gps[j]
            b_fused /= np.maximum(b_fused.sum(1, keepdims=True), 1e-12)
            belief[ids] = b_fused
            fused_out[j] = b_fused.astype(np.float32)

            chosen = submodular_greedy_select(b_fused, util_mat, k=k, use_gpu=use_gpu)
            if menu_imm is not None:
                cand_menu = menu_imm[j]
                cand_swap = merge(b_rf.argmax(1)[:, None], cand_menu, k)
                u_gr = _eval_set_utility(b_fused, util_mat, chosen)
                u_menu = _eval_set_utility(b_fused, util_mat, cand_menu)
                u_swap = _eval_set_utility(b_fused, util_mat, cand_swap)
                best_alt = np.where((u_swap > u_menu)[:, None], cand_swap, cand_menu)
                u_alt = np.maximum(u_swap, u_menu)
                chosen = np.where((u_alt > u_gr)[:, None], best_alt, chosen)
            picks[ids] = chosen
        else:
            belief[ids] = b_rf
            picks[ids] = submodular_greedy_select(b_rf, util_mat, k=k, use_gpu=use_gpu)

    return picks[d["ix"]], fused_out, enabled, changed


def mixture(d, lag, init, gps, width):
    """Local beams first, then distinct GPS candidates. Five observations per row."""
    ids = np.tile(np.asarray(init[:5], int), (len(d["p"]), 1))
    for t in range(lag, max(d["lengths"])):
        rows = d["starts"][d["lengths"] > t] + t
        prev = ids[rows-lag]
        obs = np.take_along_axis(d["p"][rows-lag], prev, axis=1)
        win = prev[np.arange(len(rows)), obs.argmax(1)]
        if t < 27:
            ids[rows] = local(win, 5)
        else:
            ids[rows] = merge(local(win, width), gps[np.searchsorted(d["ix"], rows)], 5)
    return ids[d["ix"]]


def circular_kalman(d, lag, init, prior, noise, spread):
    """Two-state wrapped position/rate filter in beam units. Vectorized over sequences.

    Transport delayed RF centroids to the current tick by the predicted rate.
    Attenuate stale observations by inflating variance with lag. All startup
    predictions before the first RF report use the source initialization.
    """
    n = len(d["starts"])
    ids = np.tile(np.asarray(init[:5], int), (len(d["p"]), 1))
    phasor = np.exp(2j*np.pi*np.arange(256)/256)
    gps = (np.angle(prior @ phasor) * 128/np.pi) % 256
    center = np.full(n, np.angle(phasor[init[:5]].mean())*128/np.pi)
    rate = np.zeros(n)
    a, b, c = np.full(n, 1600.), np.zeros(n), np.full(n, 9.)
    for t in range(lag, max(d["lengths"])):
        seq = np.flatnonzero(d["lengths"] > t)
        rows = d["starts"][seq]+t
        prev = ids[rows-lag]
        obs = np.take_along_axis(d["p"][rows-lag], prev, axis=1)
        weights = np.exp((obs - obs.max(1, keepdims=True))/2)
        rf = np.angle((phasor[prev]*weights).sum(1))*128/np.pi
        margin = obs.max(1)-np.median(obs, axis=1)
        center += rate
        a, b, c = a + 2*b + c + noise, b+c, c+noise/8
        measurements = [(rf + lag*rate[seq], np.where(margin >= 1, 9., 100.)+lag**2*c[seq])]
        if t >= 27:
            j = np.searchsorted(d["ix"], rows)
            measurements.append((gps[j], spread[j]**2))
        for value, var in measurements:
            x, y = a[seq].copy(), b[seq].copy()
            residual = (value-center[seq]+128)%256-128
            k, h = x/(x+var), y/(x+var)
            center[seq] += k*residual
            rate[seq] = np.clip(rate[seq]+h*residual, -8, 8)
            a[seq] -= k*x
            b[seq] -= k*y
            c[seq] -= h*y
        step = np.clip(np.rint(np.sqrt(a[seq])*.75), 1, 7).astype(int)
        cand = (np.rint(center[seq]).astype(int)[:, None]+step[:, None]*np.arange(-2,3))%256
        if t < 27:
            ids[rows] = cand
        else:
            # Anchoring one candidate at the GPS mode protects against a lost RF track.
            ids[rows] = merge(prior[j].argmax(1)[:, None], cand[:, [2,1,3,0,4]], 5)
    return ids[d["ix"]]
