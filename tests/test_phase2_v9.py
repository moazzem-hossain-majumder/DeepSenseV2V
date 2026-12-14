"""Unit tests for Phase 2 IMM-Bayesian tracker, submodular selector, and online CRC."""
import numpy as np


def test_imm_heading_filter_strictly_causal():
    from src.imm_bayes_v9 import imm_heading_filter

    rng = np.random.default_rng(3)
    n = 120
    # Stationary for 50 frames, then moving northeast.
    xy = np.zeros((n, 2), dtype=np.float64)
    xy[:, 0] = 33.42
    xy[:, 1] = -111.93
    xy[50:, 0] += np.arange(70) * 1.5e-5
    xy[50:, 1] += np.arange(70) * 1.5e-5
    xy += rng.normal(0.0, 1e-6, size=(n, 2))

    queries = np.arange(10, n, 2)
    default = np.zeros(len(queries), dtype=np.float64)
    psi1, kap1, pm1 = imm_heading_filter(xy, 0, queries, default)

    # Mutate coordinates strictly after query index 60.
    xy_mut = xy.copy()
    xy_mut[61:] += 0.05
    psi2, kap2, pm2 = imm_heading_filter(xy_mut, 0, queries, default)

    keep = queries <= 60
    np.testing.assert_array_equal(psi1[keep], psi2[keep])
    np.testing.assert_array_equal(kap1[keep], kap2[keep])
    np.testing.assert_array_equal(pm1[keep], pm2[keep])


def test_imm_bayes_track_strictly_causal():
    from src.imm_bayes_v9 import imm_bayes_track

    rng = np.random.default_rng(19)
    p = rng.normal(size=(187, 256))
    ix = np.arange(27, 187)
    d = dict(
        p=p,
        ix=ix,
        starts=np.array([0]),
        lengths=np.array([187]),
        speed=np.full(len(ix), 4.0),
        distance=np.full(len(ix), 20.0),
        omega=np.full(len(ix), 0.05),
    )
    idx = np.arange(256)
    cd = np.abs(idx[:, None] - idx[None, :])
    cd = np.minimum(cd, 256 - cd)
    util_mat = np.exp(-0.5 * (cd / 3.0) ** 2).astype(np.float32)

    b_gps = np.full((len(ix), 256), 1.0 / 256.0, dtype=np.float32)
    b_gps[:, 32] = 0.5
    b_gps /= b_gps.sum(1, keepdims=True)
    sigma_beam = np.full(len(ix), 4.0)
    init = np.array([30, 31, 32, 33, 34])

    picks1, _ = imm_bayes_track(d, 24, init, util_mat, b_gps, sigma_beam, use_gpu=False)

    t0 = 70
    p_mut = p.copy()
    p_mut[t0:] = -p_mut[t0:] + 30.0
    d_mut = dict(d, p=p_mut)
    picks2, _ = imm_bayes_track(d_mut, 24, init, util_mat, b_gps, sigma_beam, use_gpu=False)

    # Mutating p[t >= 70] cannot affect decisions at t < 70 + 24 (ix = t - 27 < 67).
    cutoff = t0 - 27 + 24
    np.testing.assert_array_equal(picks1[:cutoff], picks2[:cutoff])
    assert (np.diff(np.sort(picks1, axis=1), axis=1) > 0).all()


def test_submodular_diminishing_returns_and_bimodal_advantage():
    from src.imm_bayes_v9 import submodular_greedy_cpu

    idx = np.arange(256)
    cd = np.abs(idx[:, None] - idx[None, :])
    cd = np.minimum(cd, 256 - cd)
    util = np.exp(-0.5 * (cd / 2.5) ** 2).astype(np.float32)

    # Bimodal belief: 0.65 mass at beam 20, 0.35 mass at beam 150.
    b = np.zeros((1, 256), dtype=np.float32)
    b[0, 18:23] = 0.65 / 5.0
    b[0, 148:153] = 0.35 / 5.0

    # Check diminishing returns along greedy path.
    chosen = submodular_greedy_cpu(b, util, k=5)[0]
    assert len(set(chosen.tolist())) == 5
    assert (chosen >= 0).all() and (chosen < 256).all()

    def f_val(s_list):
        if not s_list:
            return 0.0
        return float((b[0] * util[:, s_list].max(1)).sum())

    gains = [f_val(chosen[: m + 1].tolist()) - f_val(chosen[:m].tolist()) for m in range(5)]
    for m in range(4):
        assert gains[m] >= gains[m + 1] - 1e-6

    # Marginal top-5 would cluster entirely around beam 20; submodular greedy must cover both modes.
    marginal_top5 = np.argsort(-b[0])[:5]
    assert f_val(chosen.tolist()) > f_val(marginal_top5.tolist())
    assert any(abs(c - 150) <= 3 for c in chosen)


def test_online_crc_observable_causality_and_rate():
    from src.imm_bayes_v9 import online_crc_eval

    rng = np.random.default_rng(99)
    n_seq = 187
    p = np.full((n_seq, 256), -40.0)
    # True peak at beam 40 with moderate neighbor spread; noise gives occasional flips.
    idx = np.arange(256)
    for t in range(n_seq):
        center = 40 + (t // 60) * 5
        cd = np.minimum(np.abs(idx - center), 256 - np.abs(idx - center))
        p[t] = -1.2 * (cd ** 2) + rng.normal(0.0, 0.5, size=256)

    ix = np.arange(27, n_seq)
    belief = np.zeros((len(ix), 256), dtype=np.float32)
    for j, t in enumerate(ix):
        center = 40 + (t // 60) * 5
        cd = np.minimum(np.abs(idx - center), 256 - np.abs(idx - center))
        w = np.exp(-0.5 * (cd / 3.0) ** 2)
        belief[j] = w / w.sum()

    cd_mat = np.minimum(np.abs(idx[:, None] - idx[None, :]), 256 - np.abs(idx[:, None] - idx[None, :]))
    k3_mat = (cd_mat <= 1).astype(np.float32)

    d = dict(
        p=p,
        power=p[ix],
        ix=ix,
        starts=np.array([0]),
        lengths=np.array([n_seq]),
        distance=np.full(len(ix), 20.0),
    )
    res = online_crc_eval(d, belief, k3_mat, lag=5, init=np.arange(5), alpha=0.05, use_gpu=False)
    assert 1.0 <= res["mean_k"] <= 8.0
    assert res["outage_pct"] <= 10.0
