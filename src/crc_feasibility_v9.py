"""Feasibility-aware observable Online CRC audit, 256-beam oracle floors, and Pareto curves."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC
from src.imm_bayes_v9 import (
    LAGS,
    OUT as P2_OUT,
    build_gps_prior,
    calibrate_panel_noise_floor,
    compute_imm_features,
    evaluate_crc_offline,
    fit_beam_kernel,
    imm_bayes_crc_track,
    imm_bayes_track,
    load_imm_scenario,
    static_crc_track,
)
from src.review_replay import deficit

TAU_GRID = np.array([0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.14, 0.22, 0.35], dtype=np.float64)


def compute_oracle_floors(train_data, test_data, snr_thresholds=(6.0, 8.0, 12.0)):
    """Compute exhaustive 256-beam minimum achievable outage under training-calibrated floors."""
    rows = []
    nf_map = {}
    for s in SC:
        nf = calibrate_panel_noise_floor(train_data[s]["power"], q=0.10)
        nf_map[s] = nf
        nf_256 = np.repeat(nf, 64)[None, :]
        for split, d_map in (("train", train_data), ("test", test_data)):
            p = d_map[s]["power"]
            oracle_snr = (p - nf_256).max(axis=1)
            for th in snr_thresholds:
                rows.append(
                    dict(
                        split=split,
                        s=str(s),
                        snr_thresh_db=float(th),
                        n_frames=int(len(p)),
                        nf_p0=float(nf[0]),
                        nf_p1=float(nf[1]),
                        nf_p2=float(nf[2]),
                        nf_p3=float(nf[3]),
                        oracle_outage_pct=float(100.0 * (oracle_snr < float(th)).mean()),
                        median_oracle_snr_db=float(np.median(oracle_snr)),
                    )
                )
    df = pd.DataFrame(rows)
    eq = (
        df.groupby(["split", "snr_thresh_db"], as_index=False)[
            ["n_frames", "nf_p0", "nf_p1", "nf_p2", "nf_p3", "oracle_outage_pct", "median_oracle_snr_db"]
        ]
        .mean()
    )
    eq["s"] = "eq_mean"
    return pd.concat([df, eq[df.columns]], ignore_index=True), nf_map


def sequence_calibrate_split_crc(
    td, lag, default, k3, m_util, train_b_gps, train_sig_b, nf_panel, snr_thresholds, c_lag, beta_gps, use_gpu=True
):
    """Calibrate sequence-unit Split-Calib (CRC-inspired) thresholds and audit monotonicity."""
    p_sc = td["power"]
    n_seq = len(td["starts"])
    seq_ranges = [
        (
            int(np.searchsorted(td["ix"], int(td["starts"][si]) + 27)),
            int(np.searchsorted(td["ix"], int(td["starts"][si]) + int(td["lengths"][si]))),
        )
        for si in range(n_seq)
    ]

    tables = {float(th): [] for th in snr_thresholds}
    for tau0 in TAU_GRID:
        res, pk_sc = imm_bayes_crc_track(
            td,
            lag,
            default,
            k3,
            m_util,
            train_b_gps,
            train_sig_b,
            noise_floor_db=nf_panel,
            snr_thresh_db=float(snr_thresholds[0]),
            alpha=0.05,
            gamma=0.0,
            tau_init=float(tau0),
            reset_mode="sequence",
            c_lag=c_lag,
            beta_gps=beta_gps,
            use_gpu=use_gpu,
            return_picks=True,
        )
        kc = res["k_chosen"]
        snr_obs = np.empty(len(p_sc), dtype=np.float64)
        for i in range(len(p_sc)):
            ch = pk_sc[i, : kc[i]]
            vals = p_sc[i, ch]
            loc = int(np.argmax(vals))
            snr_obs[i] = float(vals[loc]) - float(nf_panel[int(ch[loc]) // 64])
        for th in snr_thresholds:
            seq_losses = [float((snr_obs[j0:j1] < float(th)).mean()) for j0, j1 in seq_ranges if j1 > j0]
            r_seq = float(np.mean(seq_losses))
            m_cnt = len(seq_losses)
            r_crc = float((m_cnt * r_seq + 1.0) / (m_cnt + 1.0))
            tables[float(th)].append((float(tau0), r_seq, r_crc))
    return tables


def _select_tau_with_mode(table, alpha):
    feasible = [tau0 for tau0, _, r_crc in table if r_crc <= alpha]
    if feasible:
        return float(max(feasible)), "split_crc"
    feasible_raw = [tau0 for tau0, r_seq, _ in table if r_seq <= alpha]
    if feasible_raw:
        return float(max(feasible_raw)), "empirical_risk"
    return float(table[0][0]), "min_tau_floor"


def main():
    P2_OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((P2_OUT / "choice.json").read_text())["selected_cfg"]
    train_data = {s: load_imm_scenario(s, "train") for s in SC}
    test_data = {s: load_imm_scenario(s, "test") for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}
    kernels = {
        s: fit_beam_kernel([train_data[i]["power"] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        for s in SC
    }

    snr_thresholds = (6.0, 8.0, 12.0)
    oracle_df, nf_map = compute_oracle_floors(train_data, test_data, snr_thresholds=snr_thresholds)
    oracle_df.to_csv(P2_OUT / "crc_oracle_floors.csv", index=False)

    oracle_test = {
        (int(r.s), float(r.snr_thresh_db)): float(r.oracle_outage_pct)
        for r in oracle_df[(oracle_df.split == "test") & (oracle_df.s != "eq_mean")].itertuples(index=False)
    }

    # Cache priors & fixed-K sweeps on train/test
    test_priors, train_priors = {}, {}
    for s in SC:
        _, tk, _, td = compute_imm_features(train_data[s], sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35)
        _, tb, ts = build_gps_prior(train_data[s], td, tk, regs[s])
        train_priors[s] = (tb, ts)

        _, kap, _, dist_im = compute_imm_features(test_data[s], sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35)
        menu_im, bg, sb = build_gps_prior(test_data[s], dist_im, kap, regs[s])
        test_priors[s] = (menu_im, bg, sb)

    # 1. Feasibility & Split-Calib (CRC-inspired) audit across feasible & infeasible alphas
    alphas_audit = (0.05, 0.10, 0.15, 0.20, 0.25)
    audit_rows = []
    seq_tables = {
        (s, lag): sequence_calibrate_split_crc(
            train_data[s],
            lag,
            defaults[s],
            kernels[s][0],
            kernels[s][2],
            train_priors[s][0],
            train_priors[s][1],
            nf_map[s],
            snr_thresholds,
            cfg["c_lag"],
            cfg["beta_gps"],
        )
        for s in SC
        for lag in LAGS
    }

    fixed5_snr_out = {}
    for s in SC:
        p = test_data[s]["power"]
        nf = nf_map[s]
        menu_im, bg, sb = test_priors[s]
        for lag in LAGS:
            pk5, _ = imm_bayes_track(
                test_data[s], lag, defaults[s], kernels[s][2], bg, sb, menu_imm=menu_im, c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5
            )
            p5_obs = np.take_along_axis(p, pk5, axis=1)
            l5 = p5_obs.argmax(1)
            b5 = pk5[np.arange(len(p)), l5]
            snr5 = p5_obs[np.arange(len(p)), l5] - nf[b5 // 64]
            for th in snr_thresholds:
                fixed5_snr_out[(s, lag, th)] = float(100.0 * (snr5 < th).mean())

    static_cache = {}
    crc_cache = {}
    for th in snr_thresholds:
        for lag in LAGS:
            for alpha in alphas_audit:
                per_sc = []
                modes = []
                monos = []
                n_orac_feas = 0
                n_split_feas = 0
                for s in SC:
                    d = test_data[s]
                    p = d["power"]
                    nf = nf_map[s]
                    k3, _, m_util = kernels[s]
                    _, bg, sb = test_priors[s]
                    tab = seq_tables[(s, lag)][th]
                    r_seq_vals = np.array([row[1] for row in tab], dtype=np.float64)
                    mono = bool(np.all(np.diff(r_seq_vals) >= -1e-9))
                    monos.append(mono)
                    tau0, fmode = _select_tau_with_mode(tab, alpha)
                    modes.append(fmode)
                    if fmode == "split_crc":
                        n_split_feas += 1
                    orac = oracle_test[(s, th)]
                    if 100.0 * alpha >= orac:
                        n_orac_feas += 1

                    res_b, pk_b = imm_bayes_crc_track(
                        d, lag, defaults[s], k3, m_util, bg, sb, noise_floor_db=nf, snr_thresh_db=th,
                        alpha=alpha, gamma=0.05, reset_mode="block", c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], return_picks=True
                    )
                    off_b = evaluate_crc_offline(p, nf, pk_b, res_b["k_chosen"])
                    crc_cache[(s, lag, float(th), float(alpha))] = (res_b, off_b)
                    sc_key = (s, lag, float(th), float(tau0))
                    if sc_key not in static_cache:
                        sres_raw, _ = static_crc_track(
                            d, lag, defaults[s], k3, m_util, bg, sb, nf, th, alpha, tau0, c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], return_picks=True
                        )
                        static_cache[sc_key] = (float(sres_raw["mean_k"]), float(sres_raw["outage_pct"]))
                    ks_val, outs_val = static_cache[sc_key]
                    per_sc.append(
                        dict(
                            orac=orac,
                            mean_k=res_b["mean_k"],
                            out=res_b["outage_pct"],
                            exc=res_b["outage_pct"] - orac,
                            bnd=res_b["theoretical_bound_pct"],
                            fh=res_b["fh_reset_pct"],
                            tail=res_b["lag_tail_pct"],
                            slack=res_b["clip_slack_pct"],
                            cov=off_b["cov_pct"],
                            eta=off_b["eta"],
                            ks=ks_val,
                            outs=outs_val,
                            excs=outs_val - orac,
                            f5=fixed5_snr_out[(s, lag, th)],
                            excf5=fixed5_snr_out[(s, lag, th)] - orac,
                        )
                    )
                agg = {k: float(np.mean([r[k] for r in per_sc])) for k in per_sc[0]}
                audit_rows.append(
                    dict(
                        snr_thresh_db=float(th),
                        lag=int(lag),
                        alpha=float(alpha),
                        oracle_outage_pct=agg["orac"],
                        n_scenarios_oracle_feasible=int(n_orac_feas),
                        equal_mean_oracle_feasible=bool(100.0 * alpha >= agg["orac"]),
                        mean_k=agg["mean_k"],
                        outage_pct=agg["out"],
                        excess_outage_pct=agg["exc"],
                        theoretical_bound_pct=agg["bnd"],
                        fh_reset_pct=agg["fh"],
                        lag_tail_pct=agg["tail"],
                        clip_slack_pct=agg["slack"],
                        cov_pct=agg["cov"],
                        eta=agg["eta"],
                        train_monotone_nondecreasing=bool(all(monos)),
                        n_scenarios_split_crc_feasible=int(n_split_feas),
                        fallback_modes_used="|".join(sorted(set(modes))),
                        mean_k_split_calib=agg["ks"],
                        outage_split_calib_pct=agg["outs"],
                        excess_outage_split_calib_pct=agg["excs"],
                        outage_fixed5_pct=agg["f5"],
                        excess_outage_fixed5_pct=agg["excf5"],
                    )
                )
        print(f"Audit complete for snr_thresh_db={th}", flush=True)
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(P2_OUT / "crc_feasibility_audit.csv", index=False)

    # 2. Matched-budget Fixed-K (1..8) vs Online CRC Pareto Frontier (6.0 & 8.0 dB)
    fixed_k_cache = {}
    for s in SC:
        d = test_data[s]
        p = d["power"]
        nf = nf_map[s]
        _, _, m_util = kernels[s]
        menu_im, bg, sb = test_priors[s]
        d0 = list(defaults[s])
        for lag in LAGS:
            for k_val in range(1, 9):
                init_k = np.asarray(d0 + [b for b in range(256) if b not in d0][: max(0, k_val - len(d0))], dtype=int)
                pk_k, _ = imm_bayes_track(
                    d, lag, init_k, m_util, bg, sb, menu_imm=menu_im if k_val == 5 else None,
                    c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=k_val
                )
                off = evaluate_crc_offline(p, nf, pk_k, np.full(len(p), k_val, dtype=int))
                p_obs = np.take_along_axis(p, pk_k, axis=1)
                loc = p_obs.argmax(1)
                b_sel = pk_k[np.arange(len(p)), loc]
                snr_k = p_obs[np.arange(len(p)), loc] - nf[b_sel // 64]
                fixed_k_cache[(s, lag, k_val)] = (snr_k, off["cov_pct"], off["loss_db"], off["eta"])

    pareto_rows = []
    for th in (6.0, 8.0):
        for lag in LAGS:
            for k_val in range(1, 9):
                per_sc = []
                for s in SC:
                    snr_k, cov_k, loss_k, eta_k = fixed_k_cache[(s, lag, k_val)]
                    out_k = float(100.0 * (snr_k < th).mean())
                    orac = oracle_test[(s, th)]
                    per_sc.append(dict(orac=orac, out=out_k, exc=out_k - orac, cov=cov_k, loss=loss_k, eta=eta_k))
                agg = {k: float(np.mean([r[k] for r in per_sc])) for k in per_sc[0]}
                pareto_rows.append(
                    dict(
                        snr_thresh_db=float(th),
                        lag=int(lag),
                        family="fixed_k",
                        param=float(k_val),
                        mean_k=float(k_val),
                        oracle_outage_pct=agg["orac"],
                        outage_pct=agg["out"],
                        excess_outage_pct=agg["exc"],
                        cov_pct=agg["cov"],
                        loss_db=agg["loss"],
                        eta=agg["eta"],
                        theoretical_bound_pct=np.nan,
                    )
                )
            for alpha in (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35):
                per_sc = []
                for s in SC:
                    d = test_data[s]
                    p = d["power"]
                    nf = nf_map[s]
                    k3, _, m_util = kernels[s]
                    _, bg, sb = test_priors[s]
                    ckey = (s, lag, float(th), float(alpha))
                    if ckey in crc_cache:
                        res_b, off = crc_cache[ckey]
                    else:
                        res_b, pk_b = imm_bayes_crc_track(
                            d, lag, defaults[s], k3, m_util, bg, sb, noise_floor_db=nf, snr_thresh_db=th,
                            alpha=alpha, gamma=0.05, reset_mode="block", c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], return_picks=True
                        )
                        off = evaluate_crc_offline(p, nf, pk_b, res_b["k_chosen"])
                        crc_cache[ckey] = (res_b, off)
                    orac = oracle_test[(s, th)]
                    per_sc.append(
                        dict(
                            orac=orac,
                            mk=res_b["mean_k"],
                            out=res_b["outage_pct"],
                            exc=res_b["outage_pct"] - orac,
                            cov=off["cov_pct"],
                            loss=off["loss_db"],
                            eta=off["eta"],
                            bnd=res_b["theoretical_bound_pct"],
                        )
                    )
                agg = {k: float(np.mean([r[k] for r in per_sc])) for k in per_sc[0]}
                pareto_rows.append(
                    dict(
                        snr_thresh_db=float(th),
                        lag=int(lag),
                        family="online_crc",
                        param=float(alpha),
                        mean_k=agg["mk"],
                        oracle_outage_pct=agg["orac"],
                        outage_pct=agg["out"],
                        excess_outage_pct=agg["exc"],
                        cov_pct=agg["cov"],
                        loss_db=agg["loss"],
                        eta=agg["eta"],
                        theoretical_bound_pct=agg["bnd"],
                    )
                )
    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(P2_OUT / "crc_pareto.csv", index=False)

    print("=== 256-Beam Exhaustive Oracle Outage Floors (Test) ===")
    print(oracle_df[oracle_df.split == "test"].round(3).to_string(index=False))
    print("\n=== Feasibility Audit (6 dB) ===")
    print(audit_df[audit_df.snr_thresh_db == 6.0].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
