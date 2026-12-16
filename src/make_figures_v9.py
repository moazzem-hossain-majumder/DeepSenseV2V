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
        ("vis_gru_rf_gps1", "Vis-GRU L1 (RGB)", "#db2777", ":", "d"),
        ("res_gru_rf_gps1", "Angle-Rel. GRU L1", "#e11d48", "--", "v"),
        ("linucb_rf_gps1", "LinUCB L1", "#f59e0b", "-.", "<"),
        ("ekf_rf_gps1", "Circular EKF L1", "#0284c7", "-.", "D"),
        ("menu_hybrid1", "Menu hybrid L1", "#d97706", ":", "^"),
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
    ax2.set_ylim(0.0, 14.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.set_title("(b) Mean power deficit by speed regime")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=5, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(OUT_DIR / "fig1_regimes.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_link_crc():
    """Fig 2: Range-calibrated link spectral efficiency, handover recovery, and Online CRC."""
    lb = pd.read_csv(P3 / "link_budget_deepsense.csv")
    ho = pd.read_csv(P3 / "panel_handover.csv").set_index("method")
    crc = pd.read_csv(P2 / "crc_summary.csv")
    crc = crc[crc.rho0 == 20.0].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75))

    # Panel (a): Range-calibrated eta at rho0=15 dB + handover immediate coverage markers.
    sub = lb[lb.rho0 == 15.0].pivot(index="method", columns="range_bin", values="eta")
    methods_a = [
        ("menu_raw", "Orig.\nmenu"),
        ("menu_conditional", "Cond.\nmenu"),
        ("warm24", "Warm\nL24"),
        ("menu_hybrid24", "Hyb.\nL24"),
        ("imm_bayes24", "AC-B\nL24"),
        ("imm_bayes5", "AC-B\nL5"),
        ("menu_hybrid1", "Hyb.\nL1"),
        ("imm_bayes1", "AC-B\nL1"),
    ]
    x = np.arange(len(methods_a))
    w = 0.25
    ax1.bar(x - w, [sub.loc[m, "short"] for m, _ in methods_a], width=w, color="#0f766e", label="Short (<20 m)")
    ax1.bar(x, [sub.loc[m, "mid"] for m, _ in methods_a], width=w, color="#2563eb", label="Mid (20–50 m)")
    ax1.bar(x + w, [sub.loc[m, "long"] for m, _ in methods_a], width=w, color="#94a3b8", label="Long (≥50 m)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods_a], fontsize=7.0)
    ax1.set_ylabel("Effective Rate $\\eta$ (bit/s/Hz)")
    ax1.set_title("(a) Range-calibrated rate ($\\rho_0=15$ dB at 20 m)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Secondary axis in Panel (a)? Cleaner: annotate top handover coverage in Panel (b) vs CRC!
    # Panel (b): Feasible Online CRC (rho0=20 dB) vs Static Split-Conformal & fixed K=5.
    lags = [1, 5, 24]
    colors = {1: "#0f766e", 5: "#2563eb", 24: "#7c3aed"}
    for lag in lags:
        c2 = crc[(crc.lag == lag) & (crc.alpha == 0.02)].iloc[0]
        c5 = crc[(crc.lag == lag) & (crc.alpha == 0.05)].iloc[0]
        ks = [c5["mean_k"], 5.0, c2["mean_k"]]
        outs = [c5["outage_pct"], c5["outage_fixed5_pct"], c2["outage_pct"]]
        order = np.argsort(ks)
        ax2.plot(
            np.array(ks)[order],
            np.array(outs)[order],
            color=colors[lag],
            marker="o",
            markersize=4.5,
            linewidth=1.4,
            label=f"Online CRC L{lag}",
        )
        # Highlight fixed K=5 (square) and Static Split-Conformal alpha=0.05 (cross).
        ax2.scatter([5.0], [c5["outage_fixed5_pct"]], color=colors[lag], marker="s", s=34, zorder=5)
        ax2.scatter([c5["mean_k_static"]], [c5["outage_static_pct"]], color=colors[lag], marker="x", s=42, zorder=5)
        ax2.annotate(f"$\\alpha$=.05\n({c5['eta']:.2f})", (c5["mean_k"], c5["outage_pct"]),
                     textcoords="offset points", xytext=(-16, -15), fontsize=6.4, color=colors[lag])
        ax2.annotate(f"$\\alpha$=.02\n({c2['eta']:.2f})", (c2["mean_k"], c2["outage_pct"]),
                     textcoords="offset points", xytext=(4, 4), fontsize=6.4, color=colors[lag])

    ax2.axhline(5.0, color="#dc2626", linestyle="--", linewidth=0.9, label="Target $\\alpha=5\\%$")
    ax2.axvline(5.0, color="#64748b", linestyle=":", linewidth=0.9)
    ax2.set_xlabel("Mean Probes $E[K_t]$ (sq.=Fixed $K=5$, $\\times$=Static $\\alpha$=.05)")
    ax2.set_ylabel("Realized Outage Probability (%)")
    ax2.set_xlim(1.8, 8.2)
    ax2.set_ylim(1.8, 5.9)
    ax2.set_title("(b) Online CRC vs. Static Conformal ($\\rho_0=20$ dB)")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="lower left", fontsize=6.6, ncol=2)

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
        ("imu_gps", "IMU upper bound", "#000000", ":", "*"),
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_regimes()
    make_fig2_link_crc()
    make_fig3_3gpp_phase()
    print("Generated fig1_regimes.pdf, fig2_link_crc.pdf, fig3_3gpp_phase.pdf")


if __name__ == "__main__":
    main()
