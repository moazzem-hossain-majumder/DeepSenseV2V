"""Generate publication-quality IEEE TVT figures (PDF+PNG) and LaTeX booktabs tables strictly from frozen CSV/NPZ artifacts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LOCKED_OUT = ROOT / "results/locked_eval_v1"
LOCKED_DATA = ROOT / "data/processed/locked_eval_v1"
TVT_DIR = ROOT / "paper/TVT"
FIG_DIR = TVT_DIR / "figures"
TAB_DIR = TVT_DIR / "tables"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SHORT_NAMES = {
    "geometry_contiguous": "Geometry (top-5)",
    "gps_shift9": "GPS (shift_9)",
    "const_rescue_1": "Const-Beam Ctrl",
    "beyond64_primary": "Beyond-K64 (F0)",
    "f11_synthesis_hgb_panel_slot": "F11 (Binary Syn.)",
    "f12_gpu_neural_setcover": "F12 (GPU MixNet)",
    "f14_power_aware_f11": "F14 (Power-Aware)*",
    "f15_power_anchors_multihorizon": "F15 (Sec. MH)",
    "oracle_173action_ceiling_diag": "173-Act. Oracle (Diag.)",
}

TEX_NAMES = {
    "geometry_contiguous": r"Geometry (contiguous top-5)",
    "gps_shift9": r"GPS ($\text{shift}_9$, within-$K_{64}$)",
    "const_rescue_1": r"Constant-beam control",
    "beyond64_primary": r"Beyond-$K_{64}$ primary",
    "f11_synthesis_hgb_panel_slot": r"F11 (binary slot-risk synth.)",
    "f12_gpu_neural_setcover": r"F12 (GPU PanelMixNet)",
    "f14_power_aware_f11": r"\textbf{F14 (power-aware, champ.)}",
    "f15_power_anchors_multihorizon": r"F15 (secondary MH variant)",
    "oracle_173action_ceiling_diag": r"173-action oracle (hindsight diag.)",
}

PALETTE = {
    "val": "#56B4E9",
    "calib": "#009E73",
    "test": "#D55E00",
    "gps": "#666666",
    "ctrl": "#E69F00",
    "b64": "#56B4E9",
    "f11": "#0072B2",
    "f12": "#CC79A7",
    "f14": "#009E73",
    "f15": "#D55E00",
    "oracle": "#000000",
}


def save_fig(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1_method_ladder(comb: pd.DataFrame) -> None:
    deploy = [
        "geometry_contiguous",
        "gps_shift9",
        "const_rescue_1",
        "beyond64_primary",
        "f11_synthesis_hgb_panel_slot",
        "f12_gpu_neural_setcover",
        "f14_power_aware_f11",
        "f15_power_anchors_multihorizon",
    ]
    labels = [SHORT_NAMES[m] for m in deploy]
    y = np.arange(len(deploy))
    h = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.25), sharey=True)
    for idx, (sp, sp_lbl, col) in enumerate([
        ("val", "Val (11 blk)", PALETTE["val"]),
        ("calib", "Calib (11 blk)", PALETTE["calib"]),
        ("test", "Locked Test (13 blk)", PALETTE["test"]),
    ]):
        sub = comb[comb["split"] == sp].set_index("method").loc[deploy]
        off = (1 - idx) * h
        ax1.barh(y + off, sub["hit_3db"], height=h, color=col, alpha=0.92, label=sp_lbl)
        ax2.barh(y + off, sub["apl_db"], height=h, color=col, alpha=0.92, label=sp_lbl)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(68, 97.5)
    ax1.set_xlabel("Within-3 dB Link Survival (%) — Higher is Better")
    ax1.set_title("(a) 5-Beam Within-3 dB Success")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    ax2.set_xlim(0.0, 6.2)
    ax2.set_xlabel("Average Power Loss (dB) — Lower is Better")
    ax2.set_title("(b) 5-Beam Average Power Loss (APL)")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig1_method_ladder")


def make_fig2_accuracy_power_paradox(comb: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95), sharex=True, sharey=True)
    deploy = [
        ("geometry_contiguous", "Geometry", "s", PALETTE["gps"]),
        ("gps_shift9", "GPS", "^", PALETTE["gps"]),
        ("const_rescue_1", "Ctrl", "D", PALETTE["ctrl"]),
        ("beyond64_primary", "Beyond-K64", "v", PALETTE["b64"]),
        ("f11_synthesis_hgb_panel_slot", "F11", "P", PALETTE["f11"]),
        ("f12_gpu_neural_setcover", "F12 (GPU)", "X", PALETTE["f12"]),
        ("f14_power_aware_f11", "F14 (Champ.)", "*", PALETTE["f14"]),
        ("f15_power_anchors_multihorizon", "F15", "o", PALETTE["f15"]),
    ]
    offsets_val = {
        "geometry_contiguous": (-22, -13),
        "gps_shift9": (7, -3),
        "const_rescue_1": (8, 2),
        "beyond64_primary": (20, -14),
        "f11_synthesis_hgb_panel_slot": (34, -4),
        "f12_gpu_neural_setcover": (-16, -13),
        "f14_power_aware_f11": (16, 16),
        "f15_power_anchors_multihorizon": (42, 4),
    }
    offsets_test = {
        "geometry_contiguous": (-22, 11),
        "gps_shift9": (7, -3),
        "const_rescue_1": (8, -3),
        "beyond64_primary": (16, -24),
        "f11_synthesis_hgb_panel_slot": (34, -10),
        "f12_gpu_neural_setcover": (-18, 12),
        "f14_power_aware_f11": (18, 4),
        "f15_power_anchors_multihorizon": (16, 17),
    }
    for ax, sp, ttl, offs in [
        (axes[0], "val", "(a) Development Validation (16,643 windows)", offsets_val),
        (axes[1], "test", "(b) Locked Unseen Test (19,631 windows)", offsets_test),
    ]:
        sub = comb[comb["split"] == sp].set_index("method")
        for m, lbl, mk, col in deploy:
            x = float(sub.loc[m, "top5_exact"])
            y = float(sub.loc[m, "apl_db"])
            sz = 135 if m == "f14_power_aware_f11" else (70 if m == "f12_gpu_neural_setcover" else 48)
            ax.scatter([x], [y], s=sz, marker=mk, color=col, edgecolors="black", linewidths=0.5, zorder=4)
            dx, dy = offs[m]
            use_arrow = m in ("beyond64_primary", "f11_synthesis_hgb_panel_slot", "f14_power_aware_f11", "f15_power_anchors_multihorizon")
            ax.annotate(
                lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8,
                fontweight="bold" if m in ("f14_power_aware_f11", "f12_gpu_neural_setcover") else "normal",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6) if use_arrow else None,
            )
        ax.set_title(ttl)
        ax.set_xlabel("Top-5 Exact Beam Accuracy (%)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.invert_yaxis()  # Higher (better lower APL) toward top
    axes[0].set_ylabel("Average Power Loss (dB, inverted: up is better)")
    axes[0].set_xlim(15, 59)
    axes[0].set_ylim(6.05, 1.45)
    fig.tight_layout()
    save_fig(fig, "fig2_accuracy_power_paradox")


def make_fig3_scenario_and_loso(comb: pd.DataFrame) -> None:
    ts = comb[comb["split"] == "test"].set_index("method")
    methods = ["gps_shift9", "const_rescue_1", "f11_synthesis_hgb_panel_slot", "f14_power_aware_f11"]
    m_lbls = ["GPS (shift_9)", "Const-Beam Ctrl", "F11 (Binary)", "F14 (Power-Aware)"]
    m_cols = [PALETTE["gps"], PALETTE["ctrl"], PALETTE["f11"], PALETTE["f14"]]
    cats = ["S36", "S37", "S38", "S39", "Omit-S39\n(Macro 36-38)"]
    apl_cols = ["apl36", "apl37", "apl38", "apl39", "omit39_apl"]
    hit_cols = ["s36", "s37", "s38", "s39", "omit39_3db"]

    x = np.arange(len(cats))
    w = 0.19
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95))
    for i, (m, lbl, col) in enumerate(zip(methods, m_lbls, m_cols)):
        off = (i - 1.5) * w
        ax1.bar(x + off, [float(ts.loc[m, c]) for c in apl_cols], width=w, color=col, label=lbl)
        ax2.bar(x + off, [float(ts.loc[m, c]) for c in hit_cols], width=w, color=col, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Average Power Loss (dB) — Lower Better")
    ax1.set_title("(a) Locked Test APL by Scenario & Omit-S39")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(50, 111)
    ax2.set_ylabel("Within-3 dB Link Survival (%)")
    ax2.set_title("(b) Locked Test Within-3 dB by Scenario & Omit-S39")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    fig.tight_layout()
    save_fig(fig, "fig3_scenario_and_loso")


def make_fig4_outage_cdf_and_rescue(comb: pd.DataFrame) -> None:
    grid = np.linspace(0.0, 20.0, 201)
    plot_methods = [
        ("geometry_contiguous", "Geometry (top-5)", PALETTE["gps"], ":"),
        ("gps_shift9", "GPS (shift_9)", PALETTE["gps"], "--"),
        ("const_rescue_1", "Const-Beam Ctrl", PALETTE["ctrl"], "-."),
        ("f11_synthesis_hgb_panel_slot", "F11 (Binary)", PALETTE["f11"], "-"),
        ("f14_power_aware_f11", "F14 (Power-Aware)", PALETTE["f14"], "-"),
        ("oracle_173action_ceiling_diag", "173-Act. Oracle (Diag.)", PALETTE["oracle"], "--"),
    ]
    cdfs = {m: [] for m, _, _, _ in plot_methods}
    for s in (36, 37, 38, 39):
        with np.load(LOCKED_DATA / f"test_{s}.npz") as fd:
            p = fd["profiles"]
        pmax = p.max(1)
        row = np.arange(len(p))[:, None]
        with np.load(LOCKED_OUT / f"choices_test_{s}.npz") as fc:
            for m, _, _, _ in plot_methods:
                keys = [f"{m}_seed{sd}" for sd in (218, 42, 7)] if m.startswith("f1") else [m]
                cdf_seeds = []
                for k in keys:
                    gap = pmax - p[row, fc[k]].max(1)
                    cdf_seeds.append([(gap <= thr).mean() * 100.0 for thr in grid])
                cdfs[m].append(np.mean(cdf_seeds, axis=0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95))
    for m, lbl, col, ls in plot_methods:
        macro_cdf = np.mean(cdfs[m], axis=0)
        lw = 2.1 if m == "f14_power_aware_f11" else (1.5 if m == "f11_synthesis_hgb_panel_slot" else 1.2)
        ax1.plot(grid, macro_cdf, label=lbl, color=col, linestyle=ls, linewidth=lw)
    for thr, txt in [(1.0, "1 dB"), (3.0, "3 dB"), (10.0, "10 dB")]:
        ax1.axvline(thr, color="gray", linestyle=":", linewidth=0.9)
        ax1.text(thr + 0.25, 34, txt, fontsize=7.0, color="#444444", rotation=90, va="bottom")
    ax1.set_xlim(0, 20)
    ax1.set_ylim(30, 100)
    ax1.set_xlabel("Best-of-Five Power Deficit Threshold (dB)")
    ax1.set_ylabel("Macro Cumulative Windows (%)")
    ax1.set_title("(a) Locked Test Power-Deficit CDF (Macro S36-S39)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.92)

    # Panel (b): K64 exclusion rescues vs net losses on Locked Test
    ts = comb[comb["split"] == "test"].set_index("method")
    bar_m = ["const_rescue_1", "beyond64_primary", "f11_synthesis_hgb_panel_slot", "f14_power_aware_f11", "f15_power_anchors_multihorizon"]
    bar_l = ["Const Ctrl", "Beyond-K64", "F11", "F14*", "F15"]
    xb = np.arange(len(bar_m))
    rescued = [float(ts.loc[m, "rescued"]) for m in bar_m]
    losses = [float(ts.loc[m, "losses"]) for m in bar_m]
    excl_tot = float(ts.loc["gps_shift9", "excluded"])  # 3,193 total K64 exclusions

    ax2.bar(xb - 0.18, rescued, width=0.34, color=PALETTE["f14"], label="Rescued K64 Exclusions")
    ax2.bar(xb + 0.18, losses, width=0.34, color=PALETTE["test"], label="Losses vs GPS Baseline")
    ax2.axhline(excl_tot, color="black", linestyle="--", linewidth=0.9, label=f"Total K64 Exclusions ({int(excl_tot):,})")
    for i, (r_val, l_val) in enumerate(zip(rescued, losses)):
        ax2.text(i - 0.18, r_val + 55, f"{int(round(r_val))}", ha="center", va="bottom", fontsize=6.8)
        ax2.text(i + 0.18, l_val + 55, f"{int(round(l_val))}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bar_l)
    ax2.set_ylim(0, excl_tot * 1.32)
    ax2.set_ylabel("Locked Test Window Count (Sum S36-S39)")
    ax2.set_title("(b) K64 Exclusion Rescues vs Baseline Losses")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig4_outage_cdf_and_rescue")


def _write_tex(name: str, text: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / name).write_text(text.strip() + "\n", encoding="utf-8")


def make_tables(comb: pd.DataFrame, v2: pd.DataFrame, v4: pd.DataFrame, ctrl: pd.DataFrame) -> None:
    methods = [
        "geometry_contiguous",
        "gps_shift9",
        "const_rescue_1",
        "beyond64_primary",
        "f11_synthesis_hgb_panel_slot",
        "f12_gpu_neural_setcover",
        "f14_power_aware_f11",
        "f15_power_anchors_multihorizon",
        "oracle_173action_ceiling_diag",
    ]

    # Table 1: Val / Calib / Test Main Comparison
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-Scenario Five-Beam Forecasting Performance Across Validation (16,643 windows / 11 blocks), Held-Out Calibration (14,025 / 11), and Locked Unseen Test (19,631 / 13). All values are equal-weighted four-scenario macro means.}",
        r"\label{tab:locked_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l|rrrr|rrrr|rrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{Validation (Dev)}} & \multicolumn{4}{c|}{\textbf{Calibration (Held-Out)}} & \multicolumn{5}{c}{\textbf{Locked Test (Confirmatory)}} \\",
        r"\textbf{Method} & \textbf{Top-5} & \textbf{1 dB} & \textbf{3 dB} & \textbf{APL} & \textbf{Top-5} & \textbf{1 dB} & \textbf{3 dB} & \textbf{APL} & \textbf{Top-5} & \textbf{1 dB} & \textbf{3 dB} & \textbf{APL} & \textbf{Sev$>10$} \\",
        r"\midrule",
    ]
    by_sp = {sp: comb[comb["split"] == sp].set_index("method") for sp in ("val", "calib", "test")}
    for m in methods:
        if m == "oracle_173action_ceiling_diag":
            lines.append(r"\midrule")
        rv, rc, rt = by_sp["val"].loc[m], by_sp["calib"].loc[m], by_sp["test"].loc[m]
        lines.append(
            f"{TEX_NAMES[m]} & "
            f"{rv['top5_exact']:.2f} & {rv['hit_1db']:.2f} & {rv['hit_3db']:.2f} & {rv['apl_db']:.3f} & "
            f"{rc['top5_exact']:.2f} & {rc['hit_1db']:.2f} & {rc['hit_3db']:.2f} & {rc['apl_db']:.3f} & "
            f"{rt['top5_exact']:.2f} & {rt['hit_1db']:.2f} & {rt['hit_3db']:.2f} & {rt['apl_db']:.3f} & {rt['sev_10db']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    _write_tex("tab1_locked_main.tex", "\n".join(lines))

    # Table 2: Per-scenario and Omit-S39 on Locked Test
    ts = by_sp["test"]
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Locked Test Per-Scenario Breakdown, Leave-One-Scenario-Out Omit-S39 Robustness, and Minimum LOSO Gains over Controls.}",
        r"\label{tab:per_scenario_loso}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l|rrrr|rrrr|rr|rr}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{Within-3 dB (\%)}} & \multicolumn{4}{c|}{\textbf{APL (dB, lower better)}} & \multicolumn{2}{c|}{\textbf{Omit-S39}} & \multicolumn{2}{c}{\textbf{Min LOSO $\Delta$3dB}} \\",
        r"\textbf{Method} & \textbf{S36} & \textbf{S37} & \textbf{S38} & \textbf{S39} & \textbf{S36} & \textbf{S37} & \textbf{S38} & \textbf{S39} & \textbf{3 dB} & \textbf{APL} & \textbf{vs GPS} & \textbf{vs Ctrl} \\",
        r"\midrule",
    ]
    for m in methods[:-1]:
        r = ts.loc[m]
        lines2.append(
            f"{TEX_NAMES[m]} & "
            f"{r['s36']:.2f} & {r['s37']:.2f} & {r['s38']:.2f} & {r['s39']:.2f} & "
            f"{r['apl36']:.3f} & {r['apl37']:.3f} & {r['apl38']:.3f} & {r['apl39']:.3f} & "
            f"{r['omit39_3db']:.2f} & {r['omit39_apl']:.3f} & "
            f"{r['loso_gps_3db_min']:+.2f} & {r['loso_ctrl_3db_min']:+.2f} \\\\"
        )
    lines2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    _write_tex("tab2_per_scenario_loso.tex", "\n".join(lines2))

    # Table 3: Simple controls, RGB control, and power-aware F11->F14->F15 ablation
    c_df = ctrl.set_index("method")
    v2_df = v2.set_index("method")
    f05 = v2_df.loc["f05_rgb_beyond64"]
    r_f11 = by_sp["val"].loc["f11_synthesis_hgb_panel_slot"]
    r_f14 = by_sp["val"].loc["f14_power_aware_f11"]
    r_f15 = by_sp["val"].loc["f15_power_anchors_multihorizon"]
    t_f11 = by_sp["test"].loc["f11_synthesis_hgb_panel_slot"]
    t_f14 = by_sp["test"].loc["f14_power_aware_f11"]
    t_f15 = by_sp["test"].loc["f15_power_anchors_multihorizon"]
    lines3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Matched Controls and Key Ablations (Val and Locked Test). Simple non-contextual rules fail leave-one-scenario-out generalization; causal RGB adds no verified gain over GPS; continuous dB scoring (F14 vs F11) reduces APL on both Val and Test.}",
        r"\label{tab:controls_ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{l|rrr|r}",
        r"\toprule",
        r"\textbf{Control / Ablation Arm (Val)} & \textbf{3 dB (\%)} & \textbf{APL (dB)} & \textbf{Omit-39 $\Delta$} & \textbf{Note} \\",
        r"\midrule",
        f"GPS unchanged ($\\text{{shift}}_9$) & {c_df.loc['gps_unchanged','macro']:.2f} & {c_df.loc['gps_unchanged','loss_db']:.3f} & 0.00 pp & Base \\\\",
        f"Constant 1-beam lookup & {c_df.loc['const_rescue_1','macro']:.2f} & {c_df.loc['const_rescue_1','loss_db']:.3f} & {c_df.loc['const_rescue_1','loso_gps_omit39']:+.2f} pp & S39 trap \\\\",
        f"Fixed 5-beam (no GPS) & {c_df.loc['fixed_5_nogps','macro']:.2f} & {c_df.loc['fixed_5_nogps','loss_db']:.3f} & {c_df.loc['fixed_5_nogps','loso_gps_omit39']:+.2f} pp & Fails S38 \\\\",
        f"Fixed relative offset & {c_df.loc['fixed_rel_offset','macro']:.2f} & {c_df.loc['fixed_rel_offset','loss_db']:.3f} & {c_df.loc['fixed_rel_offset','loso_gps_omit39']:+.2f} pp & Weak \\\\",
        f"F05 synchronized RGB (9-fr.) & {f05['macro']:.2f} & {f05['loss_db']:.3f} & {f05['loso_gps_omit39']:+.2f} pp & Ties shuf. \\\\",
        r"\midrule",
        r"\textbf{Power-Aware Ablation} & \textbf{Val 3 dB / APL} & \textbf{Test 3 dB / APL} & \multicolumn{2}{r}{\textbf{Test $\Delta$ vs F11 [95\% CI]}} \\",
        r"\midrule",
        f"F11 (binary 3 dB only) & {r_f11['hit_3db']:.2f} / {r_f11['apl_db']:.3f} & {t_f11['hit_3db']:.2f} / {t_f11['apl_db']:.3f} & \\multicolumn{{2}}{{r}}{{Reference}} \\\\",
        f"F14 (+ continuous 15 dB) & {r_f14['hit_3db']:.2f} / {r_f14['apl_db']:.3f} & {t_f14['hit_3db']:.2f} / {t_f14['apl_db']:.3f} & \\multicolumn{{2}}{{r}}{{{t_f14['dapl_vs_f11']:+.3f} dB [{t_f14['dapl_vs_f11_lo']:+.3f}, {t_f14['dapl_vs_f11_hi']:+.3f}]}} \\\\",
        f"F15 (+ power anc. / MH) & {r_f15['hit_3db']:.2f} / {r_f15['apl_db']:.3f} & {t_f15['hit_3db']:.2f} / {t_f15['apl_db']:.3f} & \\multicolumn{{2}}{{r}}{{{t_f15['dapl_vs_f11']:+.3f} dB [{t_f15['dapl_vs_f11_lo']:+.3f}, {t_f15['dapl_vs_f11_hi']:+.3f}]}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    _write_tex("tab3_controls_and_ablations.tex", "\n".join(lines3))

    # Table 4: Chronological progression across Studies V1–V4
    v4_df = v4.set_index("method")
    lines4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Chronological Progression Across Exploration Studies (Val) and Confirmatory Lock. Optimization halted automatically at F16 after two consecutive misses vs F14.}",
        r"\label{tab:study_progression}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llrrrl}",
        r"\toprule",
        r"\textbf{Phase} & \textbf{Key Family / Milestone} & \textbf{Val 3 dB} & \textbf{Val 1 dB} & \textbf{Val APL} & \textbf{Gate / Decision} \\",
        r"\midrule",
        f"V0 & Geometry contiguous & {by_sp['val'].loc['geometry_contiguous','hit_3db']:.2f} & {by_sp['val'].loc['geometry_contiguous','hit_1db']:.2f} & {by_sp['val'].loc['geometry_contiguous','apl_db']:.3f} & Physical baseline \\\\",
        f"V0 & GPS ($\\text{{shift}}_9$, 1.6 s) & {by_sp['val'].loc['gps_shift9','hit_3db']:.2f} & {by_sp['val'].loc['gps_shift9','hit_1db']:.2f} & {by_sp['val'].loc['gps_shift9','apl_db']:.3f} & Within-$K_{{64}}$ base \\\\",
        f"V1 & Beyond-$K_{{64}}$ primary & {by_sp['val'].loc['beyond64_primary','hit_3db']:.2f} & {by_sp['val'].loc['beyond64_primary','hit_1db']:.2f} & {by_sp['val'].loc['beyond64_primary','apl_db']:.3f} & Standing ref $R_0$ \\\\",
        f"V2 & Best of F01--F10 (F03) & {v2_df.loc['f03_slot_risk','macro']:.2f} & --- & {v2_df.loc['f03_slot_risk','loss_db']:.3f} & 10/10 missed $R_0$ gate \\\\",
        f"V3 & F11 ($4\\times 64$ + bal. synth.) & {r_f11['hit_3db']:.2f} & {r_f11['hit_1db']:.2f} & {r_f11['apl_db']:.3f} & PASS (+0.27 LOSO) \\\\",
        f"V3 & F12 (GPU PanelMixNet) & {by_sp['val'].loc['f12_gpu_neural_setcover','hit_3db']:.2f} & {by_sp['val'].loc['f12_gpu_neural_setcover','hit_1db']:.2f} & {by_sp['val'].loc['f12_gpu_neural_setcover','apl_db']:.3f} & 41.47\\% Top-5 (paradox) \\\\",
        f"V3 & F14 (power-aware F11) & {r_f14['hit_3db']:.2f} & {r_f14['hit_1db']:.2f} & {r_f14['apl_db']:.3f} & \\textbf{{Frozen Champion}} \\\\",
        f"V4 & F15 (power anc. + MH) & {v4_df.loc['f15_power_anchors_multihorizon','hit_3db']:.2f} & {v4_df.loc['f15_power_anchors_multihorizon','hit_1db']:.2f} & {v4_df.loc['f15_power_anchors_multihorizon','apl_db']:.3f} & Miss \\#1 (plateau) \\\\",
        f"V4 & F16 (deep HGB/L1) & {v4_df.loc['f16_exact_set_db_huber','hit_3db']:.2f} & {v4_df.loc['f16_exact_set_db_huber','hit_1db']:.2f} & {v4_df.loc['f16_exact_set_db_huber','apl_db']:.3f} & Miss \\#2 $\\rightarrow$ Stop \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    _write_tex("tab4_study_progression.tex", "\n".join(lines4))


def main():
    comb = pd.read_csv(LOCKED_OUT / "combined_val_calib_test.csv")
    v2 = pd.read_csv(ROOT / "results/study_v2/family_ledger.csv")
    v4 = pd.read_csv(ROOT / "results/study_v4/v4_ledger.csv")
    ctrl = pd.read_csv(ROOT / "results/controls_v1/summary.csv")

    make_fig1_method_ladder(comb)
    make_fig2_accuracy_power_paradox(comb)
    make_fig3_scenario_and_loso(comb)
    make_fig4_outage_cdf_and_rescue(comb)
    make_tables(comb, v2, v4, ctrl)
    print(f"Generated 4 figures (PDF+PNG) in {FIG_DIR} and 4 tables in {TAB_DIR}")


if __name__ == "__main__":
    main()
