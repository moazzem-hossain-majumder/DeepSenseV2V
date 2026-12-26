"""Phase 4: Generate publication-quality IEEE TVT vector PDF figures from Phase 1-3 CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "results" / "phase1_v9"
P2 = ROOT / "results" / "phase2_v9"
P3 = ROOT / "results" / "phase3_v9"
OUT_DIR = ROOT / "paper" / "deliverables" / "current"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_regimes():
    """Fig 1: DeepSense-V2V test coverage (%) & mean loss (dB) across 5 speed regimes."""
    df = pd.concat([
        pd.read_csv(P2 / "test_summary.csv", index_col=[0, 1]),
        pd.read_csv(P2 / "external_baselines.csv", index_col=[0, 1]),
    ])
    groups = ["all", "slow", "mid", "moving", "crossing"]
    labels = ["All", "Slow\n(<0.5)", "Mid\n(0.5–3)", "Moving\n(≥3)", "Crossing"]
    methods = [
        ("menu_raw", "Original menu", "#94a3b8", "--", "o"),
        ("menu_conditional", "Cond. menu", "#475569", "-", "s"),
        ("morais_official_gps", "Morais adapted GPS", "#a16207", ":", "x"),
        ("vis360_gru_rf_gps1", "Vis360-GRU L1", "#db2777", "--", "d"),
        ("linucb_rf_gps1", "LinUCB L1", "#f59e0b", "-.", "<"),
        ("ekf_rf_gps1", "Circular EKF L1", "#0284c7", "-.", "D"),
        ("menu_hybrid1", "Menu hybrid L1", "#d97706", ":", "^"),
        ("menu_fixed_mix1", "Fixed mix L1", "#b45309", "--", "^"),
        ("imm_bayes1", "AC-Bayes L1", "#0f766e", "-", "o"),
        ("imm_bayes5", "AC-Bayes L5", "#2563eb", "-", "P"),
        ("imm_bayes24", "AC-Bayes L24", "#7c3aed", "-", "*"),
    ]

    x = np.arange(len(groups))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.95), sharex=True)
    for key, name, col, ls, mk in methods:
        hits = [df.loc[(g, key), "hit"] for g in groups]
        losses = [df.loc[(g, key), "loss"] for g in groups]
        ax1.plot(x, hits, linestyle=ls, marker=mk, markersize=4.2, linewidth=1.4, color=col, label=name)
        ax2.plot(x, losses, linestyle=ls, marker=mk, markersize=4.2, linewidth=1.4, color=col, label=name)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Within-3 dB Coverage (%)")
    ax1.set_ylim(33, 102)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.set_title("(a) Five-probe coverage by speed regime")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Mean Power Deficit (dB)")
    ax2.set_ylim(0.0, 16.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.set_title("(b) Mean power deficit by speed regime")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=5, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(OUT_DIR / "fig1_regimes.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_link_crc():
    """Fig 2: Range-calibrated link spectral efficiency & feasibility-aware SNR-probing Pareto curves."""
    lb = pd.read_csv(P3 / "link_budget_deepsense.csv")
    par = pd.read_csv(P2 / "crc_pareto.csv")
    aud = pd.read_csv(P2 / "crc_feasibility_audit.csv")
    par = par[par.snr_thresh_db == 6.0].copy()
    aud = aud[aud.snr_thresh_db == 6.0].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.85))

    # Panel (a): Range-calibrated eta at rho0=15 dB
    sub = lb[lb.rho0 == 15.0].pivot(index="method", columns="range_bin", values="eta")
    methods_a = [
        ("menu_raw", "Orig.\nmenu"),
        ("menu_conditional", "Cond.\nmenu"),
        ("menu_hybrid24", "Hyb.\nL24"),
        ("imm_bayes24", "AC-B\nL24"),
        ("imm_bayes5", "AC-B\nL5"),
        ("menu_hybrid1", "Hyb.\nL1"),
        ("menu_fixed_mix1", "FixMix\nL1"),
        ("imm_bayes1", "AC-B\nL1"),
    ]
    x = np.arange(len(methods_a))
    w = 0.25
    ax1.bar(x - w, [sub.loc[m, "short"] for m, _ in methods_a], width=w, color="#0f766e", label="Short (<20 m)")
    ax1.bar(x, [sub.loc[m, "mid"] for m, _ in methods_a], width=w, color="#2563eb", label="Mid (20–50 m)")
    ax1.bar(x + w, [sub.loc[m, "long"] for m, _ in methods_a], width=w, color="#94a3b8", label="Long (≥50 m)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods_a], fontsize=6.6)
    ax1.set_ylabel("Effective Rate $\\eta$ (bit/s/Hz)")
    ax1.set_title("(a) Range-calibrated rate ($\\rho_0=15$ dB at 20 m)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.8)

    # Panel (b): Feasibility-aware reliability vs. probing-cost Pareto curves (SNR_th = 6 dB)
    oracle_floor = float(par["oracle_outage_pct"].iloc[0])
    ax2.axhspan(10.0, oracle_floor, color="#fee2e2", alpha=0.45, zorder=0)
    ax2.axhline(
        oracle_floor,
        color="#dc2626",
        linestyle="--",
        linewidth=1.1,
        label=f"Oracle lower bound ({oracle_floor:.2f}%)",
        zorder=2,
    )

    colors = {1: "#0f766e", 5: "#2563eb", 24: "#7c3aed"}
    for lag in (1, 5, 24):
        fk = par[(par.lag == lag) & (par.family == "fixed_k") & (par.mean_k >= 2.0)].sort_values("mean_k")
        oc = par[(par.lag == lag) & (par.family == "online_crc")].sort_values("mean_k")
        a05 = aud[(aud.lag == lag) & (aud.alpha == 0.05)].iloc[0]
        ax2.plot(
            fk["mean_k"],
            fk["outage_pct"],
            color=colors[lag],
            linestyle=":",
            marker="s",
            markerfacecolor="none",
            markersize=3.8,
            linewidth=1.1,
            label=f"Fixed-K L{lag}" if lag == 1 else None,
        )
        ax2.plot(
            oc["mean_k"],
            oc["outage_pct"],
            color=colors[lag],
            linestyle="-",
            marker="o",
            markersize=4.0,
            linewidth=1.45,
            label=f"Online CRC L{lag}",
        )
        ax2.scatter([a05["mean_k_split_calib"]], [a05["outage_split_calib_pct"]], color=colors[lag], marker="x", s=38, zorder=5)

    ax2.axvline(5.0, color="#64748b", linestyle=":", linewidth=0.8)
    ax2.set_xlabel("Mean Probes $E[K_t]$ (sq.=Fixed-$K\\in[2..8]$, $\\times$=Split-Calib)")
    ax2.set_ylabel("Training-floor outage (%)")
    ax2.set_xlim(1.8, 8.2)
    ax2.set_ylim(12.2, 23.8)
    ax2.set_title("(b) Outage and probe cost ($\\gamma_{\\mathrm{req}}=6$ dB)")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.2, ncol=1)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_link_crc.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_3gpp_phase():
    """Fig 3: Held-out 3GPP TR 37.885 48-drive phase diagram (seed=202699)."""
    ph = pd.read_csv(P3 / "sim_3gpp_phase.csv")
    methods = [
        ("raw_gps", "Raw GPS", "#94a3b8", "--", "o"),
        ("hold_gps", "Hold GPS", "#475569", "-.", "s"),
        ("imm_gps", "AC-GPS", "#0284c7", "-", "D"),
        ("imu_gps", "Noisy IMU", "#000000", ":", "*"),
        ("fixed_hybrid1", "Fixed hybrid L1", "#d97706", "--", "^"),
        ("imm_bayes_frozen1", "AC-Frozen L1", "#e11d48", ":", "v"),
        ("imm_bayes1", "AC-Bayes L1", "#0f766e", "-", "o"),
        ("imm_crc1", "AC-CRC L1", "#7c3aed", "-", "P"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True)
    for ax, p_blk, title in zip(
        axes,
        [0.0, 0.25],
        ["(a) LoS + multipath ($p_{\\mathrm{blk}} = 0$)", "(b) Markov NLoS blockage ($p_{\\mathrm{blk}} = 0.25$)"],
    ):
        sub = ph[ph.p_blk == p_blk]
        for key, name, col, ls, mk in methods:
            s_df = sub[sub.method == key].sort_values("sigma_p")
            ax.plot(
                s_df["sigma_p"],
                s_df["cov_pct"],
                linestyle=ls,
                marker=mk,
                markersize=4.5,
                linewidth=1.45,
                color=col,
                label=name,
            )
        ax.set_xlabel("Correlated GNSS Noise $\\sigma_p$ (m)")
        ax.set_xticks([0.25, 0.75, 1.5, 2.5])
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].set_ylabel("Within-3 dB Coverage (%)")
    axes[0].set_ylim(5, 100)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT_DIR / "fig3_3gpp_phase.pdf", bbox_inches="tight")
    plt.close(fig)


def export_tails():
    """Recompute scenario-wise tail counts from the local replay."""
    import json
    import joblib
    from src import selection_v5 as v
    from src.feedback_v8 import CACHE as V8_CACHE, SC, load as load_v8
    from src.imm_bayes_v9 import build_gps_prior, compute_imm_features, fit_beam_kernel, imm_bayes_track, load_imm_scenario
    from src.phase1_baselines_v9 import track_v9
    from src.review_replay import deficit

    cfg = json.loads((P2 / "choice.json").read_text())["selected_cfg"]
    train_p = {s: load_imm_scenario(s, "train")["power"] for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}

    gaps_pool = {k: [] for k in ("menu_raw", "menu_conditional", "menu_hybrid1", "menu_fixed_mix1", "imm_bayes1", "imm_bayes5", "imm_bayes24")}
    for s in SC:
        d_v8 = load_v8(s, "test")
        d_im = load_imm_scenario(s, "test")
        _, _, m_util = fit_beam_kernel([train_p[i] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        _, kap, _, dist_imm = compute_imm_features(d_im, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35)
        menu_imm, b_gps, sig_b = build_gps_prior(d_im, dist_imm, kap, regs[s])
        with np.load(V8_CACHE / f"test_{s}.npz") as fv8:
            g_raw = fv8["menu_raw_0"]
            g_cond = fv8["menu_conditional_0"]
        p_t = d_im["power"]
        gaps_pool["menu_raw"].append(deficit(p_t, g_raw))
        gaps_pool["menu_conditional"].append(deficit(p_t, g_cond))
        gaps_pool["menu_hybrid1"].append(deficit(p_t, track_v9(d_v8, 1, defaults[s], "hybrid", guide=g_cond)))
        gaps_pool["menu_fixed_mix1"].append(deficit(p_t, track_v9(d_v8, 1, defaults[s], "fixed_mix", guide=g_cond)))
        for lag in (1, 5, 24):
            pk, _ = imm_bayes_track(
                d_im, lag, defaults[s], m_util, b_gps, sig_b, menu_imm=menu_imm, c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5
            )
            gaps_pool[f"imm_bayes{lag}"].append(deficit(p_t, pk))

    rows = [(method, s, i, len(arr), int((arr > th).sum()))
            for method, arrays in gaps_pool.items() for s, arr in zip(SC, arrays, strict=True)
            for i, th in enumerate(np.linspace(0., 15., 151))]
    pd.DataFrame(rows, columns=["method","s","tenths","n","exceed"]).to_csv(
        ROOT/"results/review_v11/tails.csv", index=False)


def make_fig4_cdf_and_stress():
    """Reproduce both panels using public aggregate counts."""
    data = pd.read_csv(ROOT/"results/review_v11/tails.csv")
    rates = (100*data.exceed/data.n).groupby([data.method,data.tenths]).mean()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.84))
    thresh = np.linspace(0.0, 15.0, 151)
    styles_cdf = [
        ("menu_raw", "Original menu", "#94a3b8", "--"),
        ("menu_conditional", "Cond. menu", "#475569", "-."),
        ("menu_hybrid1", "Menu hybrid L1", "#d97706", ":"),
        ("menu_fixed_mix1", "Fixed mix L1", "#b45309", "--"),
        ("imm_bayes24", "AC-Bayes L24", "#7c3aed", "-"),
        ("imm_bayes5", "AC-Bayes L5", "#2563eb", "-"),
        ("imm_bayes1", "AC-Bayes L1", "#0f766e", "-"),
    ]
    for key, label, col, ls in styles_cdf:
        ccdf = rates.loc[key].to_numpy()
        ax1.semilogy(thresh, np.maximum(ccdf, 0.05), linestyle=ls, linewidth=1.5, color=col, label=label)
    ax1.axvline(3.0, color="#64748b", linestyle=":", linewidth=0.8)
    ax1.axvline(10.0, color="#dc2626", linestyle=":", linewidth=0.8)
    ax1.set_xlabel("Power Deficit Threshold $\\delta$ (dB)")
    ax1.set_ylabel("Tail Probability $\\Pr(D_t > \\delta)$ (%)")
    ax1.set_ylim(0.15, 100.0)
    ax1.set_title("(a) DeepSense-V2V power-deficit tail CCDF")
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5,1.17), fontsize=6.6,
               ncol=3, columnspacing=.7, handlelength=1.5, handletextpad=.3)

    stress = pd.read_csv(P3 / "stress_dhaka_summary.csv")
    cases = ["reference", "gps2m", "yaw", "blockage", "reversed", "combined"]
    clabels = ["Ref.", "GNSS\n2 m", "Yaw\n7°", "Block\n25 dB", "Panel\nFlip", "Comb."]
    m_specs = [
        ("f14_open", "Open-Loop F14", "#64748b"),
        ("fixed_hybrid1", "Fixed Hyb. L1", "#d97706"),
        ("ac_bayes1", "Resp L1", "#0f766e"),
        ("ac_crc1", "AC-CRC L1", "#7c3aed"),
    ]
    x = np.arange(len(cases))
    w = 0.20
    for idx_m, (mk, lbl, col) in enumerate(m_specs):
        vals = [stress[(stress.case == c) & (stress.method == mk)]["cov_pct"].iloc[0] for c in cases]
        ax2.bar(x + (idx_m - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, fontsize=7.0)
    ax2.set_ylabel("Within-3 dB Coverage (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 32-drive simulated fault suite")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5,1.17), fontsize=6.6, ncol=2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_cdf_trajectory.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_regimes()
    from src.analysis_v11 import plot
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        plot()
    make_fig3_3gpp_phase()
    make_fig4_cdf_and_stress()
    print("Generated fig1_regimes.pdf, fig2_robustness.pdf, fig3_3gpp_phase.pdf, fig4_cdf_trajectory.pdf")


if __name__ == "__main__":
    main()
