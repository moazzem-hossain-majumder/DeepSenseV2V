"""Phase 3B: Range-Calibrated Link-Budget & Panel-Handover Analysis on DeepSense-V2V Test Blocks."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC, load as load_v8
from src.imm_bayes_v9 import (
    OUT as P2_OUT,
    build_gps_prior,
    compute_imm_features,
    fit_beam_kernel,
    imm_bayes_track,
    load_imm_scenario,
)
from src.phase1_baselines_v9 import track_v9
from src.review_replay import deficit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3_v9"
LAGS = (1, 5, 24)


def collect_test_predictions():
    """Reconstruct exact (N, 5) test predictions for v8, Phase 1, and frozen Phase 2 policies."""
    choice = json.loads((P2_OUT / "choice.json").read_text())
    cfg = choice["selected_cfg"]

    train_powers = {s: load_imm_scenario(s, "train")["power"] for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}

    bundles = {}
    for s in SC:
        d_v8 = load_v8(s, "test")
        d_im = load_imm_scenario(s, "test")
        assert np.array_equal(d_v8["ix"], d_im["ix"])

        _, _, m_util = fit_beam_kernel([train_powers[i] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        _, kappa, _, dist_imm = compute_imm_features(
            d_im, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35
        )
        menu_imm, b_gps, sigma_beam = build_gps_prior(d_im, dist_imm, kappa, regs[s])

        preds = {}
        with np.load(V8_CACHE / f"test_{s}.npz") as f:
            for m in ("menu_raw", "menu_conditional", "cold1", "cold5", "cold24", "warm1", "warm5", "warm24"):
                preds[m] = f[f"{m}_0"]

        guide = preds["menu_conditional"]
        for lag in LAGS:
            preds[f"menu_hybrid{lag}"] = track_v9(d_v8, lag, defaults[s], "hybrid", guide=guide)
            preds[f"menu_fixed_mix{lag}"] = track_v9(d_v8, lag, defaults[s], "fixed_mix", guide=guide)
            preds[f"imm_bayes{lag}"], _ = imm_bayes_track(
                d_im,
                lag,
                defaults[s],
                m_util,
                b_gps,
                sigma_beam,
                menu_imm=menu_imm,
                c_lag=cfg["c_lag"],
                beta_gps=cfg["beta_gps"],
                k=5,
                gate_mode="gauss",
            )
            preds[f"imm_bayes_resp{lag}"], _ = imm_bayes_track(
                d_im,
                lag,
                defaults[s],
                m_util,
                b_gps,
                sigma_beam,
                menu_imm=menu_imm,
                c_lag=cfg["c_lag"],
                beta_gps=cfg["beta_gps"],
                k=5,
                gate_mode="bayes_resp",
            )
        preds["imm_menu_gps"] = menu_imm
        bundles[s] = (d_v8, d_im, preds)
    return bundles


def compute_link_budget(bundles):
    """Compute range-calibrated spectral efficiency and outage across range strata."""
    rows = []
    for s, (d_v8, d_im, preds) in bundles.items():
        p = d_im["power"]
        dist = d_im["distance"]
        r_bins = [
            ("all", np.ones(len(p), dtype=bool)),
            ("short", dist < 20.0),
            ("mid", (dist >= 20.0) & (dist < 50.0)),
            ("long", dist >= 50.0),
        ]
        for method, ids in preds.items():
            gap = deficit(p, ids).astype(np.float64)
            lag = int(method[4:]) if method.startswith("warm") else 0
            k_eff = 5.0 + (256.0 - 5.0) * lag * len(d_im["starts"]) / len(d_im["p"])
            airtime = 1.0 - 0.001 * k_eff
            for rho0 in (10.0, 15.0, 20.0):
                rho_raw = rho0 + 20.0 * np.log10(20.0 / np.maximum(dist, 3.0))
                rho_r = np.clip(rho_raw, 0.0, 30.0)
                rho_phys = np.minimum(rho_raw, 30.0)
                snr = rho_r - gap
                snr_phys = rho_phys - gap
                eta = airtime * np.log2(1.0 + 10.0 ** (snr / 10.0))
                out0 = (snr < 0.0).astype(float) * 100.0
                out3 = (snr < 3.0).astype(float) * 100.0
                unclip_out0 = (snr_phys < 0.0).astype(float) * 100.0
                oracle_unclip0 = (rho_phys < 0.0).astype(float) * 100.0
                for rbin, msk in r_bins:
                    if not msk.any():
                        continue
                    rows.append(
                        dict(
                            s=s,
                            method=method,
                            rho0=rho0,
                            range_bin=rbin,
                            n=int(msk.sum()),
                            k_eff=k_eff,
                            eta=float(eta[msk].mean()),
                            outage_0db=float(out0[msk].mean()),
                            outage_3db=float(out3[msk].mean()),
                            unclipped_outage_0db=float(unclip_out0[msk].mean()),
                            oracle_unclipped_outage_0db=float(oracle_unclip0[msk].mean()),
                            excess_unclipped_outage_0db=float(unclip_out0[msk].mean() - oracle_unclip0[msk].mean()),
                            loss_db=float(gap[msk].mean()),
                            cov_pct=float(100.0 * (gap[msk] <= 3.0).mean()),
                        )
                    )
    df = pd.DataFrame(rows)
    # Equal-scenario average (matching DeepSense-V2V reporting convention).
    agg = (
        df.groupby(["rho0", "range_bin", "method"], as_index=False)[
            [
                "k_eff",
                "eta",
                "outage_0db",
                "outage_3db",
                "unclipped_outage_0db",
                "oracle_unclipped_outage_0db",
                "excess_unclipped_outage_0db",
                "loss_db",
                "cov_pct",
            ]
        ]
        .mean()
        .sort_values(["rho0", "range_bin", "eta"], ascending=[True, True, False])
    )
    return agg


def compute_panel_handovers(bundles):
    """Evaluate immediate coverage and recovery latency on winning-panel handover frames."""
    per_sc = []
    for s, (d_v8, d_im, preds) in bundles.items():
        p_all = d_im["p"]
        ix = d_im["ix"]
        # Identify scored frames where true best panel changes from previous frame.
        best_panel_all = p_all.argmax(1) // 64
        handover_j = []
        seq_end_j = []
        for seq_i in range(len(d_im["starts"])):
            st = int(d_im["starts"][seq_i])
            ln = int(d_im["lengths"][seq_i])
            j0 = int(np.searchsorted(ix, st + 27))
            j1 = int(np.searchsorted(ix, st + ln))
            for t in range(28, ln):
                row = st + t
                if best_panel_all[row] != best_panel_all[row - 1]:
                    handover_j.append(int(np.searchsorted(ix, row)))
                    seq_end_j.append(j1)

        handover_j = np.asarray(handover_j, dtype=int)
        seq_end_j = np.asarray(seq_end_j, dtype=int)
        p = d_im["power"]

        for method, ids in preds.items():
            gap = deficit(p, ids).astype(np.float64)
            ok = gap <= 3.0
            rec_times = np.empty(len(handover_j), dtype=np.float64)
            for idx_h, (jh, j_end) in enumerate(zip(handover_j, seq_end_j)):
                hi = min(j_end, jh + 11)
                hits = np.flatnonzero(ok[jh:hi])
                rec_times[idx_h] = float(hits[0]) if len(hits) else 11.0
            per_sc.append(
                dict(
                    s=s,
                    method=method,
                    n_handovers=len(handover_j),
                    imm_cov_pct=float(100.0 * ok[handover_j].mean()),
                    imm_loss_db=float(gap[handover_j].mean()),
                    mean_rec_frames=float(rec_times.mean()),
                    rec_within_5_pct=float(100.0 * (rec_times <= 5.0).mean()),
                )
            )

    df = pd.DataFrame(per_sc)
    tot_h = int(df.groupby("s")["n_handovers"].first().sum())
    agg = df.groupby("method", as_index=False)[
        ["imm_cov_pct", "imm_loss_db", "mean_rec_frames", "rec_within_5_pct"]
    ].mean()
    agg["total_handovers"] = tot_h
    return agg.sort_values("imm_cov_pct", ascending=False)


def compute_pathloss_shadowing_sensitivity(bundles):
    """Evaluate range-calibrated link budget under n in {2.0, 2.5, 3.0} + 3.5 dB shadowing."""
    rng = np.random.default_rng(218)
    sh_map = {s: rng.normal(0.0, 3.5, size=len(d_im["distance"])) for s, (_, d_im, _) in bundles.items()}
    rows = []
    for s, (_, d_im, preds) in bundles.items():
        p = d_im["power"]
        dist = d_im["distance"]
        sh = sh_map[s]
        for method, ids in preds.items():
            gap = deficit(p, ids).astype(np.float64)
            lag = int(method[4:]) if method.startswith("warm") else 0
            k_eff = 5.0 + (256.0 - 5.0) * lag * len(d_im["starts"]) / len(d_im["p"])
            airtime = 1.0 - 0.001 * k_eff
            for n_exp in (2.0, 2.5, 3.0):
                rho_r = np.clip(
                    15.0 + 10.0 * n_exp * np.log10(20.0 / np.maximum(dist, 3.0)) + sh,
                    0.0,
                    30.0,
                )
                snr = rho_r - gap
                eta = airtime * np.log2(1.0 + 10.0 ** (snr / 10.0))
                out0 = (snr < 0.0).astype(float) * 100.0
                out3 = (snr < 3.0).astype(float) * 100.0
                rows.append(
                    dict(
                        s=s,
                        n_exp=n_exp,
                        sigma_shadow_db=3.5,
                        method=method,
                        eta=float(eta.mean()),
                        outage_0db=float(out0.mean()),
                        outage_3db=float(out3.mean()),
                    )
                )
    df = pd.DataFrame(rows)
    return (
        df.groupby(["n_exp", "sigma_shadow_db", "method"], as_index=False)[
            ["eta", "outage_0db", "outage_3db"]
        ]
        .mean()
        .sort_values(["n_exp", "eta"], ascending=[True, False])
    )


def compute_empirical_snr_grid(power_db):
    """Estimate per-panel 10th-percentile hardware noise floor N0 and gain-invariant linear SNR."""
    p_arr = np.asarray(power_db, dtype=np.float64)
    p_lin = 10.0 ** (p_arr / 10.0)
    panels = p_lin.reshape(*p_arr.shape[:-1], 4, 64)
    n0_panel = np.quantile(panels, 0.10, axis=-1, keepdims=True)
    n0_beam = np.repeat(n0_panel, 64, axis=-1).reshape(p_arr.shape)
    return np.maximum((p_lin - n0_beam) / np.maximum(n0_beam, 1e-18), 0.0)


def compute_empirical_sinr_and_doppler(
    bundles,
    tau_probe_us=100.0,
    tau_sw_list=(0.0, 5.0, 20.0),
    scs_hz=120e3,
    fc_hz=62.64e9,
):
    """Evaluate empirical per-panel SINR with 62.64 GHz Doppler ICI and beam-switching overhead."""
    c_light = 299792458.0
    frame_us = 100000.0
    rows = []
    for s, (_, d_im, preds) in bundles.items():
        p = d_im["power"]
        snr_grid = compute_empirical_snr_grid(p)
        v_mps = np.maximum(np.asarray(d_im["speed"], dtype=np.float64), 0.0)
        f_dop = (v_mps / c_light) * fc_hz
        # Robertson-Kaiser / Russell-Stuber second-order OFDM ICI floor: 1/12 * (2*pi*f_D / Delta_f)^2
        sigma_ici_sq = ((2.0 * np.pi * f_dop / scs_hz) ** 2) / 12.0

        for method, ids in preds.items():
            ids_arr = np.asarray(ids, dtype=int)
            p_sel = np.take_along_axis(p, ids_arr, axis=1)
            best_col = p_sel.argmax(1, keepdims=True)
            b_sel = np.take_along_axis(ids_arr, best_col, axis=1)[:, 0]
            snr_sel = snr_grid[np.arange(len(p)), b_sel]
            sinr_dop = snr_sel / (1.0 + sigma_ici_sq * snr_sel)

            snr_db_nodop = 10.0 * np.log10(np.maximum(snr_sel, 1e-12))
            sinr_db_dop = 10.0 * np.log10(np.maximum(sinr_dop, 1e-12))
            lag = int(method[4:]) if method.startswith("warm") else 0
            k_eff = 5.0 + (256.0 - 5.0) * lag * len(d_im["starts"]) / len(d_im["p"])

            for tau_sw in tau_sw_list:
                airtime = max(1.0 - k_eff * (tau_probe_us + tau_sw) / frame_us, 0.0)
                eta_nodop = airtime * np.log2(1.0 + snr_sel)
                eta_dop = airtime * np.log2(1.0 + sinr_dop)
                rows.append(
                    dict(
                        s=s,
                        tau_sw_us=float(tau_sw),
                        method=method,
                        k_eff=float(k_eff),
                        eta_emp=float(eta_dop.mean()),
                        eta_emp_nodoppler=float(eta_nodop.mean()),
                        outage_3db_emp=float(100.0 * (sinr_db_dop < 3.0).mean()),
                        outage_6db_emp=float(100.0 * (sinr_db_dop < 6.0).mean()),
                        med_snr_emp_db=float(np.median(sinr_db_dop)),
                        med_snr_nodop_db=float(np.median(snr_db_nodop)),
                    )
                )
    df = pd.DataFrame(rows)
    return (
        df.groupby(["tau_sw_us", "method"], as_index=False)[
            ["k_eff", "eta_emp", "eta_emp_nodoppler", "outage_3db_emp", "outage_6db_emp", "med_snr_emp_db", "med_snr_nodop_db"]
        ]
        .mean()
        .sort_values(["tau_sw_us", "eta_emp"], ascending=[True, False])
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = collect_test_predictions()
    lb = compute_link_budget(bundles)
    ho = compute_panel_handovers(bundles)
    sens = compute_pathloss_shadowing_sensitivity(bundles)
    emp = compute_empirical_sinr_and_doppler(bundles)

    lb.to_csv(OUT / "link_budget_deepsense.csv", index=False)
    ho.to_csv(OUT / "panel_handover.csv", index=False)
    sens.to_csv(OUT / "link_budget_sensitivity.csv", index=False)
    emp.to_csv(OUT / "link_budget_empirical_doppler.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== Range-Calibrated Link Budget (DeepSense-V2V Test, rho0=15 dB at 20m, all) ===")
    print(lb[(lb.rho0 == 15.0) & (lb.range_bin == "all")].round(3).to_string(index=False))
    print("\n=== Panel-Handover Recovery (DeepSense-V2V Test) ===")
    print(ho.round(3).to_string(index=False))
    print("\n=== Path-Loss & Shadowing Sensitivity (3.5 dB shadowing, all) ===")
    print(sens[sens.method.isin(["menu_conditional", "menu_hybrid1", "imm_bayes1", "imm_bayes5", "imm_bayes24"])].round(3).to_string(index=False))
    print("\n=== Empirical Hardware-Floor SINR + 62.64 GHz Doppler + Switching (tau_sw=5 us) ===")
    print(emp[emp.tau_sw_us == 5.0].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
