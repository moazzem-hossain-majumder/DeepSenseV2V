"""Unit and output-integrity tests for Phase 3 (3GPP TR 37.885 V2V sim + link budget)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3_v9"


def test_3gpp_path_loss_monotonic_and_blockage():
    from src.sim_3gpp_v2v_v9 import path_loss_db

    dists = np.array([5.0, 10.0, 25.0, 50.0, 100.0])
    for env in ("urban", "highway"):
        pl_los = path_loss_db(dists, env=env, blocked=False, shadow_db=0.0)
        pl_nlos = path_loss_db(dists, env=env, blocked=True, shadow_db=0.0)
        assert (np.diff(pl_los) > 0).all()
        np.testing.assert_allclose(pl_nlos - pl_los, 20.0, atol=1e-9)


def test_four_panel_ula_azimuth_mapping():
    from src.sim_3gpp_v2v_v9 import panel_array_gain_linear

    azimuths_deg = [0.0, 90.0, 180.0, -90.0]
    expected_panels = [0, 1, 2, 3]
    for az_deg, exp_panel in zip(azimuths_deg, expected_panels):
        gains = panel_array_gain_linear(np.deg2rad(az_deg))
        assert gains.shape == (256,)
        best_beam = int(np.argmax(gains))
        assert best_beam // 64 == exp_panel
        # Center of panel (steering 0 deg) is near local index 31 or 32.
        assert abs((best_beam % 64) - 31.5) <= 1.0


def test_cartesian_imm_heading_strictly_causal():
    from src.sim_3gpp_v2v_v9 import _cartesian_imm_heading

    rng = np.random.default_rng(42)
    xy = np.cumsum(rng.normal(0.5, 0.2, size=(100, 2)), axis=0)
    psi1, kap1, spd1, om1 = _cartesian_imm_heading(xy)

    xy_mut = xy.copy()
    xy_mut[50:] += 200.0
    psi2, kap2, spd2, om2 = _cartesian_imm_heading(xy_mut)

    np.testing.assert_array_equal(psi1[:50], psi2[:50])
    np.testing.assert_array_equal(kap1[:50], kap2[:50])
    np.testing.assert_array_equal(spd1[:50], spd2[:50])
    np.testing.assert_array_equal(om1[:50], om2[:50])


def test_phase3_outputs_complete_and_valid():
    for fname in (
        "sim_3gpp_summary.csv",
        "sim_3gpp_phase.csv",
        "link_budget_deepsense.csv",
        "panel_handover.csv",
        "link_budget_sensitivity.csv",
        "link_budget_empirical_doppler.csv",
        "stress_dhaka_summary.csv",
    ):
        path = OUT / fname
        assert path.exists(), f"Missing {path}"
        df = pd.read_csv(path)
        assert len(df) > 0
        if fname == "stress_dhaka_summary.csv":
            core_cols = ["case", "method", "mean_k", "cov_pct", "loss_db", "severe_pct"]
            assert not df[core_cols].isnull().any().any(), f"NaNs in core columns of {fname}"
            ac1 = df[df["method"] == "ac_bayes1"]
            assert len(ac1) == 6
            contrast_cols = [c for c in df.columns if c.startswith("delta_") or c.startswith("ci_")]
            assert not ac1[core_cols + contrast_cols].isnull().any().any(), f"NaNs in ac_bayes1 contrasts of {fname}"
            crc1 = df[df["method"] == "ac_crc1"]
            assert len(crc1) == 6
            assert not crc1["crc_outage_pct"].isnull().any(), f"NaNs in crc_outage_pct of {fname}"
        else:
            assert not df.isnull().any().any(), f"NaNs found in {fname}"
    assert (OUT / "sim_3gpp_choice.json").exists(), "Missing sim_3gpp_choice.json"


def test_empirical_sinr_gain_invariance_and_doppler_output():
    from src.link_budget_v9 import compute_empirical_snr_grid

    rng = np.random.default_rng(123)
    p_db = rng.uniform(-45.0, -5.0, size=(20, 256))
    snr1 = compute_empirical_snr_grid(p_db)

    # Arbitrarily scale each 64-beam panel's linear gain by different constants G_p
    gains_db = np.repeat(10.0 * np.log10([0.1, 7.3, 42.0, 1000.0]), 64)[None, :]
    snr2 = compute_empirical_snr_grid(p_db + gains_db)
    np.testing.assert_allclose(snr1, snr2, atol=1e-9, rtol=1e-9)

    emp = pd.read_csv(OUT / "link_budget_empirical_doppler.csv")
    assert set(emp["tau_sw_us"].unique()) == {0.0, 5.0, 20.0}
    sub5 = emp[emp["tau_sw_us"] == 5.0]
    eta_b1 = float(sub5[sub5["method"] == "imm_bayes1"]["eta_emp"].iloc[0])
    eta_h1 = float(sub5[sub5["method"] == "menu_hybrid1"]["eta_emp"].iloc[0])
    eta_m = float(sub5[sub5["method"] == "menu_conditional"]["eta_emp"].iloc[0])
    assert eta_b1 > eta_h1 > eta_m


def test_frozen_confirmation_manifest_and_outputs():
    import hashlib
    import json

    fc_csv = OUT / "frozen_confirmation_3gpp.csv"
    fc_json = OUT / "frozen_confirmation_manifest.json"
    assert fc_csv.exists() and fc_json.exists()
    df = pd.read_csv(fc_csv)
    assert len(df) > 0 and not df.isnull().any().any()
    assert (df["n_drives"] == 96).all()

    man = json.loads(fc_json.read_text())
    assert man["total_drives"] == 96
    for rel_path, expected_sha in man["frozen_sha256"].items():
        # Restore the original manifest's line endings across Git checkout modes.
        data = (ROOT / rel_path).read_bytes().replace(b"\r\n", b"\n")
        if rel_path == "results/phase3_v9/sim_3gpp_choice.json":
            data = data.replace(b"\n", b"\r\n")
        actual_sha = hashlib.sha256(data).hexdigest()
        assert actual_sha == expected_sha, f"Frozen artifact modified after confirmation: {rel_path}"
