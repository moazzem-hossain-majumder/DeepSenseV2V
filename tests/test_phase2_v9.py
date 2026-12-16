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


def test_closed_loop_crc_zero_unprobed_leakage():
    from src.imm_bayes_v9 import imm_bayes_crc_track

    rng = np.random.default_rng(99)
    n_seq = 187
    p = np.full((n_seq, 256), -40.0)
    idx = np.arange(256)
    for t in range(n_seq):
        center = 40 + (t // 60) * 5
        cd = np.minimum(np.abs(idx - center), 256 - np.abs(idx - center))
        p[t] = -1.2 * (cd ** 2) + rng.normal(0.0, 0.5, size=256)

    ix = np.arange(27, n_seq)
    b_gps = np.full((len(ix), 256), 1.0 / 256.0, dtype=np.float32)
    b_gps[:, 40] = 0.6
    b_gps /= b_gps.sum(1, keepdims=True)
    cd_mat = np.minimum(np.abs(idx[:, None] - idx[None, :]), 256 - np.abs(idx[:, None] - idx[None, :]))
    k3_mat = (cd_mat <= 1).astype(np.float32)
    util_mat = np.exp(-0.5 * (cd_mat / 2.5) ** 2).astype(np.float32)

    d = dict(
        p=p,
        power=p[ix],
        ix=ix,
        starts=np.array([0]),
        lengths=np.array([n_seq]),
        speed=np.full(len(ix), 4.0),
        distance=np.full(len(ix), 20.0),
        omega=np.full(len(ix), 0.05),
    )
    init = np.array([38, 39, 40, 41, 42])
    res1 = imm_bayes_crc_track(
        d, lag=5, init=init, k3_mat=k3_mat, util_mat=util_mat, b_gps=b_gps,
        sigma_beam=np.full(len(ix), 4.0), alpha=0.05, rho0=15.0, use_gpu=False
    )
    assert 1.0 <= res1["mean_k"] <= 8.0
    assert res1["outage_pct"] <= 10.0

    # Mutate ALL unprobed beams on warm-up row t=20 (only init beams 38..42 were probed),
    # keeping values strictly below p[20].max(), and verify bit-for-bit identical output.
    p_mut = p.copy()
    mask_unprobed = np.ones(256, dtype=bool)
    mask_unprobed[init] = False
    p_mut[20, mask_unprobed] = p[20].max() - 30.0
    d_mut = dict(d, p=p_mut, power=p_mut[ix])
    res2 = imm_bayes_crc_track(
        d_mut, lag=5, init=init, k3_mat=k3_mat, util_mat=util_mat, b_gps=b_gps,
        sigma_beam=np.full(len(ix), 4.0), alpha=0.05, rho0=15.0, use_gpu=False
    )
    assert res1 == res2


def test_rf_timestamp_monotonicity():
    from pathlib import Path
    import pandas as pd
    import pytest

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    if not (raw_dir / "scenario36" / "scenario36.csv").exists():
        pytest.skip("Raw DeepSense-V2V CSVs not present")

    def parse_t(s):
        h, m, sec = s.split("-")
        return int(h) * 3600 + int(m) * 60 + float(sec)

    for s in (36, 37, 38, 39):
        df = pd.read_csv(
            raw_dir / f"scenario{s}" / f"scenario{s}.csv",
            usecols=["seq_index", "unit1_pwr1"],
        )
        t_rf = df["unit1_pwr1"].str.extract(r"pwr_([\d\-\.]+)\.txt")[0].map(parse_t).to_numpy()
        seq = df["seq_index"].to_numpy()
        same_seq = seq[1:] == seq[:-1]
        dt = t_rf[1:][same_seq] - t_rf[:-1][same_seq]
        assert (dt > 0.0).all(), f"Non-monotonic RF timestamp within sequence in Scenario {s}"


def test_adaptive_circular_return_modes():
    from src.imm_bayes_v9 import imm_heading_filter

    n = 120
    xy = np.zeros((n, 2), dtype=np.float64)
    xy[:, 0] = 33.42
    xy[:, 1] = -111.93
    xy[60:, 0] += np.arange(60) * 5.0e-5
    queries = np.arange(10, n, 2)
    default = np.zeros(len(queries), dtype=np.float64)
    _, _, pm, mu = imm_heading_filter(xy, 0, queries, default, return_modes=True)
    assert mu.shape == (len(queries), 2)
    assert (mu > 0.0).all() and (mu < 1.0).all()
    np.testing.assert_allclose(mu.sum(1), 1.0, atol=1e-9)
    assert pm[queries < 55].mean() < 0.25
    assert pm[queries > 80].mean() > 0.75


def test_external_ekf_ucb_valid_and_zero_leakage():
    from src.external_baselines_v9 import run_ekf_tracker, run_ucb_bandit

    rng = np.random.default_rng(7)
    n_seq = 187
    p = np.full((n_seq, 256), -45.0)
    idx = np.arange(256)
    for t in range(n_seq):
        cd = np.minimum(np.abs(idx - 40), 256 - np.abs(idx - 40))
        p[t] = -1.1 * (cd ** 2) + rng.normal(0.0, 0.4, size=256)

    ix = np.arange(27, n_seq)
    d = dict(
        p=p,
        ix=ix,
        starts=np.array([0]),
        lengths=np.array([n_seq]),
        speed=np.full(len(ix), 4.0),
        distance=np.full(len(ix), 20.0),
    )
    init = np.array([38, 39, 40, 41, 42])
    theta_gps = np.zeros(len(ix))
    kappa_gps = np.full(len(ix), 12.0)
    sigma_beam = np.full(len(ix), 4.0)
    b_gps = np.full((len(ix), 256), 1.0 / 256.0)
    b_gps[:, 40] = 0.5
    b_gps /= b_gps.sum(1, keepdims=True)

    ekf1 = run_ekf_tracker(d, 5, init, theta_gps, kappa_gps, sigma_beam)
    ucb1 = run_ucb_bandit(d, 5, init, b_gps)
    for arr in (ekf1, ucb1):
        assert arr.shape == (len(ix), 5)
        assert (arr >= 0).all() and (arr < 256).all()
        assert (np.diff(np.sort(arr, axis=1), axis=1) > 0).all()

    p_mut = p.copy()
    mask_unprobed = np.ones(256, dtype=bool)
    mask_unprobed[init] = False
    p_mut[20, mask_unprobed] = p[20].max() - 25.0
    d_mut = dict(d, p=p_mut)
    ekf2 = run_ekf_tracker(d_mut, 5, init, theta_gps, kappa_gps, sigma_beam)
    ucb2 = run_ucb_bandit(d_mut, 5, init, b_gps)
    np.testing.assert_array_equal(ekf1, ekf2)
    np.testing.assert_array_equal(ucb1, ucb2)


def test_phase2_crc_outputs_include_feasible_and_static():
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[1] / "results" / "phase2_v9"
    crc = pd.read_csv(root / "crc_summary.csv")
    assert not crc.isnull().any().any()
    assert 20.0 in set(crc["rho0"].tolist())
    assert {"outage_static_pct", "mean_k_static", "eta_static"}.issubset(crc.columns)

    ext = pd.read_csv(root / "external_baselines.csv")
    assert not ext.isnull().any().any()
    assert "res_gru_rf_gps1" in set(ext["method"].tolist())

    abl = pd.read_csv(root / "ablation_train.csv")
    assert not abl.isnull().any().any()
    assert {"full_ac_bayes", "no_menu_blend", "no_innov_gate", "exact_bayes_resp", "toeplitz_only", "hard_3ms_heading"}.issubset(
        set(abl["variant"].tolist())
    )
    assert {"morais_official_gps", "vis360_gru_rf_gps1", "trans_rf_gps1", "vis_gru_rf_gps1", "linucb_rf_gps1"}.issubset(
        set(ext["method"].tolist())
    )

    paired = pd.read_csv(root / "paired.csv")
    ext_p = pd.read_csv(root / "external_paired.csv")
    for df_p in (paired, ext_p):
        assert {"rw_p", "stud_low", "stud_high", "perm_p"}.issubset(df_p.columns)
        assert (df_p["rw_p"] > 0.0).all() and (df_p["rw_p"] <= 1.0).all()
        assert (df_p["perm_p"] > 0.0).all() and (df_p["perm_p"] <= 1.0).all()

    for extra_csv in ("official_challenge_metrics.csv", "complexity_profile.csv"):
        df_ex = pd.read_csv(root / extra_csv)
        assert len(df_ex) > 0
        assert not df_ex.select_dtypes(include=[np.number]).drop(columns=["gpu_ms"], errors="ignore").isnull().any().any()


def test_exact_block_signflip_stepdown_properties():
    from src.imm_bayes_v9 import exact_block_signflip_stepdown

    rng = np.random.default_rng(77)
    # 13 blocks with clear positive shift on H0, weak on H1, noise on H2
    u = rng.normal(loc=np.array([0.8, 0.25, 0.0]), scale=0.35, size=(13, 3))
    p_orig = exact_block_signflip_stepdown(u)
    assert p_orig.shape == (3,)
    min_possible = 2.0 / (2 ** 13)
    assert (p_orig >= min_possible - 1e-12).all() and (p_orig <= 1.0).all()

    # Exact invariance under arbitrary permutation of independent blocks
    perm_idx = rng.permutation(13)
    p_shuf = exact_block_signflip_stepdown(u[perm_idx])
    np.testing.assert_allclose(p_orig, p_shuf, atol=1e-12)


def test_romano_wolf_stepdown_monotonic_and_valid():
    from src.imm_bayes_v9 import romano_wolf_stepdown

    rng = np.random.default_rng(2026)
    pts = np.array([3.5, 1.8, 0.2], dtype=np.float64)
    boots = rng.normal(loc=pts[None, :], scale=np.array([0.4, 0.5, 0.6])[None, :], size=(2000, 3))
    rw_p, s_lo, s_hi = romano_wolf_stepdown(pts, boots)
    assert rw_p.shape == (3,)
    assert (rw_p > 0.0).all() and (rw_p <= 1.0).all()
    # Larger effect size |t_0| > |t_1| > |t_2| must yield non-decreasing stepdown p-values
    assert rw_p[0] <= rw_p[1] <= rw_p[2]
    assert (s_lo <= pts).all() and (pts <= s_hi).all()


def test_rgb_timestamp_audit_causal_24row_shift():
    from pathlib import Path
    import pandas as pd
    import pytest

    root = Path(__file__).resolve().parents[1]
    audit_path = root / "results" / "phase2_v9" / "rgb_timestamp_audit.csv"
    if not audit_path.exists():
        pytest.skip("RGB timestamp audit CSV not generated")
    df = pd.read_csv(audit_path)
    assert len(df) == 8
    assert not df.isnull().any().any()
    assert (df["shifted24_min_s"] >= 1.0).all()
    assert (df["front_shifted24_min_s"] >= 1.0).all()
