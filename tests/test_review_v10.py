"""Audit review evidence from a public checkout without local training artifacts."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.phase1_baselines_v9 import track_v9
from src.imm_bayes_v9 import paired_bootstrap_against_refs
from src.review_v10 import summary

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "results/phase2_v9"
P3 = ROOT / "results/phase3_v9"
OUT = ROOT / "results/review_v10"
CUR = ROOT / "paper/deliverables/current"


@pytest.mark.parametrize("mode", ["fixed_mix", "hybrid"])
def test_persistence_uses_only_previous_observed_winner(mode):
    power = np.zeros((29, 256))
    power[:, 12] = 3
    power[:, 240] = 100  # hidden from probes
    d = dict(starts=np.array([0]), lengths=np.array([29]), ix=np.array([27, 28]),
             p=power, uncertain=np.ones(2, dtype=bool))
    args = (d, 1, np.arange(10, 15), mode)
    guide = np.tile(np.arange(40, 45), (2, 1))
    picks, point = track_v9(*args, guide=guide, return_point=True)
    np.testing.assert_array_equal(picks, track_v9(*args, guide=guide))
    assert (point == 12).all() and (picks[:, 0] != point).all()
    power[27, 40] = 10
    _, changed = track_v9(*args, guide=guide, return_point=True)
    np.testing.assert_array_equal(changed, [12, 40])


def test_challenge_and_reference_replay():
    c = pd.read_csv(P2 / "official_challenge_metrics.csv").set_index("method")
    points = pd.read_csv(OUT / "persistence.csv")
    assert (points.groupby("method").n.sum() == 16796).all()
    for method, grp in points.groupby("method"):
        assert c.loc[method, "pre_probe_top1_pct"] == pytest.approx(grp.persistence.mean())
    for name in c.index:
        if name not in set(points.method) | {"morais_official_gps"} and not name.startswith("imm_bayes"):
            assert np.isnan(c.loc[name, "pre_probe_top1_pct"])
    rates = pd.read_csv(OUT / "floor_sensitivity.csv")
    assert len(rates) == 72 and not rates.duplicated(["source", "s", "method"]).any()
    assert rates.groupby(["method", "s"])[["coverage", "loss", "severe"]].nunique().eq(1).all().all()
    emp = pd.read_csv(P3 / "link_budget_empirical_doppler.csv").query("tau_sw_us == 5").set_index("method")
    supp = (CUR / "supplement.tex").read_text(encoding="utf-8")
    for (source, method), part in rates.groupby(["source", "method"]):
        assert part.n.sum() == 16796
        if source == "offline_sweep":
            np.testing.assert_allclose([part.eta.mean(), part.outage3.mean()],
                                       emp.loc[method, ["eta_emp", "outage_3db_emp"]].to_numpy(float), atol=1e-5)
        if method in {"imm_bayes1", "menu_fixed_mix1"}:
            assert f"{part.eta.mean():.4f}" in supp
            assert f"{part.outage3.mean():.2f}" in supp


def test_offline_feasibility_and_dominance():
    audit, grid = summary()
    saved = pd.read_csv(OUT / "dominance.csv", keep_default_na=False, dtype={"dominating_k": str})
    pd.testing.assert_frame_equal(saved, grid)
    feasible = audit.oracle_outage_pct <= audit.alpha * 100
    assert (audit.equal_mean_oracle_feasible == feasible).all()
    assert (len(audit), feasible.sum(), audit.attained.sum()) == (45, 18, 8)
    assert audit.groupby("snr_thresh_db").attained.sum().tolist() == [5, 3, 0]
    assert (audit.outage_pct >= audit.outage_fixed5_pct).all()
    assert (len(grid), grid.dominated.sum()) == (42, 12)


def test_block_replay_from_public_rows():
    blocks = pd.concat([pd.read_csv(ROOT / "results/phase1_v9/test_blocks.csv"),
                        pd.read_csv(P2 / "test_blocks.csv")], ignore_index=True)
    replay = paired_bootstrap_against_refs(blocks[blocks.group == "all"])
    recorded = pd.read_csv(P2 / "paired.csv").query("group == 'all'").reset_index(drop=True)
    pd.testing.assert_frame_equal(replay, recorded, atol=1e-7, rtol=1e-7)
    c = recorded.query("method == 'imm_bayes1' and ref == 'menu_fixed_mix1' and metric == 'hit'").iloc[0]
    assert c.stud_low < 0 < c.sim_low and c.perm_p < 0.05 < c.rw_p


def test_simulation_protocol_and_nearby_budgets():
    sim = pd.read_csv(OUT / "confirmation.csv")
    assert sim.seed.eq(91478261).all() and sim.drives.eq(64).all() and sim.n.eq(64*173).all()
    assert set(sim.p_blk) == {0., .25} and set(sim.sigma_p) == {.25, .75, 1.5, 2.5}
    pair = sim.pivot(index=["p_blk", "sigma_p"], columns="method", values="cov_pct")
    delta = pair.imm_bayes_frozen1 - pair.fixed_hybrid1
    assert len(delta) == 8 and (delta > 0).all() and round(delta.mean(), 2) == 8.44
    df = pd.read_csv(P3 / "sim_3gpp_budget_matched_cond.csv")
    for lag, k in [(5, 6), (24, 7)]:
        q = df[df.lag == lag].pivot(index=["p_blk", "sigma_p"], columns="method", values="cov_pct")
        assert (q[f"imm_crc{lag}"] > q[f"imm_bayes_k{k}"]).sum() == 6


def test_streaming_replay_evidence():
    log = pd.read_csv(OUT / "streaming.csv")
    assert len(log) == 8 and not log.duplicated(["s", "gate"]).any()
    assert (log.exact + log.ties == log.n).all()
    assert log.groupby("gate").exact.sum().to_dict() == {"gauss": 16796, "bayes_resp": 16795}
    assert (log.p50_ms > 0).all()


def test_startup_features_ignore_future_fixes():
    from src.startup_v10 import past_only
    from src.sim_3gpp_v2v_v9 import simulate_drive

    def disturbed(*args):
        d = simulate_drive(*args)
        d["gps_rx"][5:] += 100
        d["gps_tx"][5:] -= 250
        return d

    ref = past_only(.75, .25, 2)
    alt = past_only(.75, .25, 2, driver=disturbed)
    for name in ["rel_imm", "rel_hold", "spd_del", "kap_del", "rng_del", "omg_del", "sig_p_del"]:
        np.testing.assert_array_equal(ref[name][:, :29], alt[name][:, :29])
    assert not np.array_equal(ref["rel_imm"][:, 29:], alt["rel_imm"][:, 29:])
