"""Phase 9 integrity tests: bit-exact streaming, persistent memory, link-budget, oracle floors, and 3GPP budget matching."""
import json
from pathlib import Path
import pytest
import joblib
import numpy as np
import pandas as pd

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC
from src.imm_bayes_v9 import (
    OUT as P2_OUT,
    build_gps_prior,
    compute_imm_features,
    fit_beam_kernel,
    imm_bayes_track,
    load_imm_scenario,
)
from src.streaming_v9 import replay_scenario_streaming

ROOT = Path(__file__).resolve().parents[1]
P3_OUT = ROOT / "results" / "phase3_v9"


@pytest.mark.local_data
def test_streaming_engine_matches_batch_scenario36_bit_exact():
    if not (ROOT / "data/processed/locked_eval_v1/test_36.npz").exists():
        pytest.skip("Requires local DeepSense inputs and fitted caches. See README.")
    cfg = json.loads((P2_OUT / "choice.json").read_text())["selected_cfg"]
    d36 = load_imm_scenario(36, "test")
    train_p = [load_imm_scenario(i, "train")["power"] for i in SC if i != 36]
    _, _, m_util = fit_beam_kernel(train_p, w_u=0.5, m_prior=20.0)
    reg36 = joblib.load(v.CACHE / "k64_s36.joblib")
    def36 = joblib.load(V8_CACHE / "fold36.joblib")[0]

    _, kap, _, dist_im = compute_imm_features(d36, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35)
    menu_im, b_gps, sig_b = build_gps_prior(d36, dist_im, kap, reg36)

    for gate_mode in ("gauss", "bayes_resp"):
        picks_batch, _ = imm_bayes_track(
            d36,
            1,
            def36,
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
            36,
            split="test",
            lag=1,
            gate_mode=gate_mode,
            use_trees=True,
            cfg=cfg,
            util_mat=m_util,
            reg=reg36,
            default=def36,
            n_warmup_skip=20,
        )
        assert np.array_equal(picks_batch, picks_stream), f"Streaming mismatch on Scenario 36 ({gate_mode})"
        assert len(t_ms) == len(d36["ix"]) - 20
        assert mem["total_kb"] > 1000.0
        assert mem["n_tree_nodes"] > 0


def test_challenge_and_complexity_outputs_complete():
    ch = pd.read_csv(P2_OUT / "official_challenge_metrics.csv")
    for col in (
        "exact_best_in5_pct",
        "post_probe_top1_pct",
        "pre_probe_top1_pct",
        "sel_top1_pct",
        "open_top1_pct",
        "open_apl1_db",
    ):
        assert col in ch.columns
    ac1 = ch[ch.method == "imm_bayes1"].iloc[0]
    fx1 = ch[ch.method == "menu_fixed_mix1"].iloc[0]
    assert np.isnan(ac1["open_top1_pct"]) and np.isnan(ac1["open_apl1_db"])
    assert ac1["cov_3db_pct"] > fx1["cov_3db_pct"]

    comp = pd.read_csv(P2_OUT / "complexity_profile.csv")
    full_row = comp[comp.method == "AC-Bayes (Full Streaming, CPU)"].iloc[0]
    geom_row = comp[comp.method == "AC-Bayes-Geom (0 Trees, Full Streaming, CPU)"].iloc[0]
    assert full_row["state_memory_kb"] > geom_row["state_memory_kb"]
    assert full_row["cpu_p99_ms"] >= full_row["cpu_p95_ms"] >= full_row["cpu_p50_ms"] > 0.0


def test_link_budget_and_handover_include_fixed_mix_and_unclipped():
    lb = pd.read_csv(P3_OUT / "link_budget_deepsense.csv")
    ho = pd.read_csv(P3_OUT / "panel_handover.csv")
    emp = pd.read_csv(P3_OUT / "link_budget_empirical_doppler.csv")
    for name in ("menu_fixed_mix1", "menu_fixed_mix5", "menu_fixed_mix24", "imm_bayes_resp1"):
        assert name in set(lb["method"]), f"{name} missing from link_budget_deepsense.csv"
        assert name in set(ho["method"]), f"{name} missing from panel_handover.csv"
        assert name in set(emp["method"]), f"{name} missing from link_budget_empirical_doppler.csv"
    for col in ("unclipped_outage_0db", "oracle_unclipped_outage_0db", "excess_unclipped_outage_0db"):
        assert col in lb.columns
        assert not lb[col].isnull().any()


def test_oracle_floors_feasibility_and_3gpp_budget_match():
    of = pd.read_csv(P2_OUT / "crc_oracle_floors.csv")
    fa = pd.read_csv(P2_OUT / "crc_feasibility_audit.csv")
    pa = pd.read_csv(P2_OUT / "crc_pareto.csv")
    assert not of.isnull().any().any()
    assert not fa.isnull().any().any()
    eq6 = of[(of.split == "test") & (of.s == "eq_mean") & (of.snr_thresh_db == 6.0)].iloc[0]
    assert 13.0 < eq6["oracle_outage_pct"] < 14.0
    assert (fa["excess_outage_pct"] >= 0.0).all()
    assert (fa["outage_pct"] <= fa["theoretical_bound_pct"] + 1e-9).all()
    assert len(pa) == 2 * 3 * (8 + 7)

    bm = pd.read_csv(P3_OUT / "sim_3gpp_budget_matched.csv")
    assert not bm.isnull().any().any()
    assert set(bm[bm.method.str.startswith("imm_bayes_k")]["k_budget"].unique()) == {5.0, 6.0, 7.0}
