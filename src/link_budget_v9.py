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
                rho_r = np.clip(rho0 + 20.0 * np.log10(20.0 / np.maximum(dist, 3.0)), 0.0, 30.0)
                snr = rho_r - gap
                eta = airtime * np.log2(1.0 + 10.0 ** (snr / 10.0))
                out0 = (snr < 0.0).astype(float) * 100.0
                out3 = (snr < 3.0).astype(float) * 100.0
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
                            loss_db=float(gap[msk].mean()),
                            cov_pct=float(100.0 * (gap[msk] <= 3.0).mean()),
                        )
                    )
    df = pd.DataFrame(rows)
    # Equal-scenario average (matching DeepSense-V2V reporting convention).
    agg = (
        df.groupby(["rho0", "range_bin", "method"], as_index=False)[
            ["k_eff", "eta", "outage_0db", "outage_3db", "loss_db", "cov_pct"]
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = collect_test_predictions()
    lb = compute_link_budget(bundles)
    ho = compute_panel_handovers(bundles)
    sens = compute_pathloss_shadowing_sensitivity(bundles)

    lb.to_csv(OUT / "link_budget_deepsense.csv", index=False)
    ho.to_csv(OUT / "panel_handover.csv", index=False)
    sens.to_csv(OUT / "link_budget_sensitivity.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== Range-Calibrated Link Budget (DeepSense-V2V Test, rho0=15 dB at 20m, all) ===")
    print(lb[(lb.rho0 == 15.0) & (lb.range_bin == "all")].round(3).to_string(index=False))
    print("\n=== Panel-Handover Recovery (DeepSense-V2V Test) ===")
    print(ho.round(3).to_string(index=False))
    print("\n=== Path-Loss & Shadowing Sensitivity (3.5 dB shadowing, all) ===")
    print(sens[sens.method.isin(["menu_conditional", "menu_hybrid1", "imm_bayes1", "imm_bayes5", "imm_bayes24"])].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
