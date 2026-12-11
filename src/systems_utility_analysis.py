"""Read-only wireless systems utility, wall-clock latency, and Scenario 38 physical failure diagnostics on locked test artifacts."""
import io
import json
from pathlib import Path
import platform
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn.functional as F

from src import context_v1 as cv1
from src import trajectory_v1 as tr
from src import beyond64 as b64
from src.beyond64 import c, features as features_b64
from src.conservative_geometry import observed_geometry, wrap
from src.locked_eval_v1 import (
    F11_CFG_TUPLES,
    LOCKED_DATA_DIR,
    OUT_DIR,
    SCENARIOS,
    causal_multihorizon_by_seq,
    compute_base_gps_inputs,
    compute_pos_in_seq,
    histories_by_seq,
)
from src.study_v2_common import ROOT, SEEDS, atomic_write_text
from src.study_v3_f11 import OUT as F11_OUT, decode_f11, predict_f11_components
from src.study_v3_f12_gpu import OUT as F12_OUT, PanelMixNet, build_beam_features, decode_panelmix_choices
from src.study_v3_f14_power import OUT as F14_OUT, decode_f14, predict_f14_components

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
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "ideal": "#000000",
    "oracle": "#444444",
    "f14": "#009E73",
    "f11": "#0072B2",
    "beyond64": "#56B4E9",
    "ctrl": "#E69F00",
    "gps": "#666666",
    "f12": "#CC79A7",
    "geom": "#D55E00",
    "k64": "#8C564B",
    "k256": "#D55E00",
}


def save_fig(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Analysis A: Effective Spectral Efficiency & Probing-Overhead Trade-Off
# ---------------------------------------------------------------------------

def run_spectral_efficiency_analysis():
    tp_sec = 100e-6  # 100 us per probe (illustrative analytical single-RF schedule)
    snrs_db = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    frames_ms = [10, 15, 20, 25, 30, 40, 50, 75, 100]

    methods_meta = [
        ("geometry_contiguous", 5, False),
        ("gps_shift9", 5, False),
        ("const_rescue_1", 5, False),
        ("beyond64_primary", 5, False),
        ("f11_synthesis_hgb_panel_slot", 5, True),
        ("f12_gpu_neural_setcover", 5, True),
        ("f14_power_aware_f11", 5, True),
        ("f15_power_anchors_multihorizon", 5, True),
        ("oracle_173action_ceiling_diag", 5, False),
        ("serial_k64_oracle", 64, False),
        ("exhaustive_k256", 256, False),
    ]

    gaps_by_method_scen = {m: {} for m, _, _ in methods_meta}
    for s in SCENARIOS:
        with np.load(LOCKED_DATA_DIR / f"test_{s}.npz") as fd:
            g, t, p = fd["gps"], fd["times"], fd["profiles"]
        ca_meta = json.loads((tr.PRIOR / f"fold{s}.json").read_text(encoding="utf-8"))
        _, _, _, _, _, order = compute_base_gps_inputs(g, t, int(ca_meta["offset"]), ca_meta["base"])
        pmax = p.max(1)
        row = np.arange(len(p))[:, None]
        with np.load(OUT_DIR / f"choices_test_{s}.npz") as fc:
            for m, _, is_ms in methods_meta:
                if m == "serial_k64_oracle":
                    gaps_by_method_scen[m][s] = [pmax - np.take_along_axis(p, order, 1).max(1)]
                elif m == "exhaustive_k256":
                    gaps_by_method_scen[m][s] = [np.zeros_like(pmax)]
                elif is_ms:
                    gaps_by_method_scen[m][s] = [pmax - p[row, fc[f"{m}_seed{sd}"]].max(1) for sd in SEEDS]
                else:
                    gaps_by_method_scen[m][s] = [pmax - p[row, fc[m]].max(1)]

    def _raw_se(gaps_s_dict, snr_db):
        snr_lin = 10.0 ** (snr_db / 10.0)
        scen_means = []
        for s in SCENARIOS:
            seed_vals = [float(np.log2(1.0 + snr_lin * (10.0 ** (-gap / 10.0))).mean(dtype="d"))
                         for gap in gaps_s_dict[s]]
            scen_means.append(np.mean(seed_vals))
        return float(np.mean(scen_means))

    # Table vs SNR at Tf = 20 ms
    tf_ref = 0.020
    snr_rows = []
    for snr_db in snrs_db:
        ideal_se = float(np.log2(1.0 + 10.0 ** (snr_db / 10.0)))
        snr_rows.append(dict(
            snr_db=snr_db, frame_ms=20.0, method="ideal_zero_overhead", k_probes=0,
            raw_se_bps_hz=ideal_se, overhead_frac=0.0, eff_se_bps_hz=ideal_se,
        ))
        for m, k_p, _ in methods_meta:
            raw_se = _raw_se(gaps_by_method_scen[m], snr_db)
            oh = min(1.0, (k_p * tp_sec) / tf_ref)
            eff = max(0.0, 1.0 - oh) * raw_se
            snr_rows.append(dict(
                snr_db=snr_db, frame_ms=20.0, method=m, k_probes=k_p,
                raw_se_bps_hz=raw_se, overhead_frac=oh, eff_se_bps_hz=eff,
            ))
    df_se = pd.DataFrame(snr_rows)
    df_se.to_csv(OUT_DIR / "spectral_efficiency.csv", index=False)

    # Table vs frame duration Tf at gamma0 = 15 dB
    frame_rows = []
    for tf_ms in frames_ms:
        tf_s = tf_ms / 1000.0
        for m, k_p, _ in methods_meta:
            raw_se = _raw_se(gaps_by_method_scen[m], 15.0)
            oh = min(1.0, (k_p * tp_sec) / tf_s)
            eff = max(0.0, 1.0 - oh) * raw_se
            frame_rows.append(dict(
                frame_ms=tf_ms, snr_db=15.0, method=m, k_probes=k_p,
                raw_se_bps_hz=raw_se, overhead_frac=oh, eff_se_bps_hz=eff,
            ))
    df_fr = pd.DataFrame(frame_rows)
    df_fr.to_csv(OUT_DIR / "spectral_efficiency_vs_frame.csv", index=False)

    # Plot Fig 5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95))
    plot_a = [
        ("ideal_zero_overhead", "Ideal No-Overhead Upper Bound", COLORS["ideal"], ":", 1.3),
        ("oracle_173action_ceiling_diag", "173-Act. Oracle (K=5, Diag.)", COLORS["oracle"], "--", 1.2),
        ("f14_power_aware_f11", "F14 Power-Aware (K=5)*", COLORS["f14"], "-", 2.2),
        ("f11_synthesis_hgb_panel_slot", "F11 Binary (K=5)", COLORS["f11"], "-", 1.4),
        ("const_rescue_1", "Const-Beam Ctrl (K=5)", COLORS["ctrl"], "-.", 1.3),
        ("gps_shift9", "GPS shift_9 (K=5)", COLORS["gps"], "--", 1.3),
        ("f12_gpu_neural_setcover", "F12 GPU MixNet (K=5)", COLORS["f12"], "-.", 1.4),
    ]
    for m, lbl, col, ls, lw in plot_a:
        sub = df_se[df_se["method"] == m]
        ax1.plot(sub["snr_db"], sub["eff_se_bps_hz"], label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax1.set_xlim(0, 20)
    ax1.set_ylim(0, 7.0)
    ax1.set_xlabel(r"Optimal-Beam SNR $\gamma_0$ (dB)")
    ax1.set_ylabel("Effective Spectral Efficiency (bps/Hz)")
    ax1.set_title(r"(a) Locked Test Eff. SE ($T_f=20$ ms, $t_p=100\ \mu$s)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.93)

    plot_b = [
        ("f14_power_aware_f11", "F14 Power-Aware (K=5, 0.5 ms)*", COLORS["f14"], "-", 2.2),
        ("gps_shift9", "GPS shift_9 (K=5, 0.5 ms)", COLORS["gps"], "--", 1.4),
        ("f12_gpu_neural_setcover", "F12 GPU MixNet (K=5, 0.5 ms)", COLORS["f12"], "-.", 1.4),
        ("serial_k64_oracle", "Serial K=64 Sweep (6.4 ms)", COLORS["k64"], ":", 1.6),
        ("exhaustive_k256", "Exhaustive 256-Sweep (25.6 ms)", COLORS["k256"], "-", 1.6),
    ]
    for m, lbl, col, ls, lw in plot_b:
        sub = df_fr[df_fr["method"] == m]
        ax2.plot(sub["frame_ms"], sub["eff_se_bps_hz"], label=lbl, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3)
    ax2.axvline(20.0, color="#666666", linestyle=":", linewidth=0.9)
    ax2.text(21.5, 0.35, r"$T_f=20$ ms", fontsize=7.0, color="#444444")
    ax2.set_xlim(10, 100)
    ax2.set_ylim(0, 5.5)
    ax2.set_xlabel(r"Beam-Management Frame Duration $T_f$ (ms)")
    ax2.set_ylabel("Effective SE at 15 dB SNR (bps/Hz)")
    ax2.set_title(r"(b) Probing-Overhead Trade-Off ($\gamma_0=15$ dB)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93)

    fig.tight_layout()
    save_fig(fig, "fig5_spectral_efficiency")
    return df_se, df_fr


# ---------------------------------------------------------------------------
# Analysis B: Measured Wall-Clock Inference Latency & Deployment Footprint
# ---------------------------------------------------------------------------

def _serialized_mb(obj) -> float:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=0)
    return len(buf.getvalue()) / (1024.0 * 1024.0)


def _count_tree_params(model_obj) -> int:
    if hasattr(model_obj, "estimators_"):
        return int(sum(est.tree_.node_count for est in model_obj.estimators_))
    if hasattr(model_obj, "_predictors"):
        return int(sum(len(pred[0].nodes) for pred in model_obj._predictors))
    return 0


def run_latency_and_footprint():
    s = 36
    with np.load(LOCKED_DATA_DIR / f"test_{s}.npz") as f:
        g, t, rows, seq_ids = f["gps"], f["times"], f["rows"], f["seq_index"]

    ca_meta = json.loads((tr.PRIOR / f"fold{s}.json").read_text(encoding="utf-8"))
    ca_models = joblib.load(tr.PRIOR / f"fold{s}.joblib")
    offset = int(ca_meta["offset"])
    base_ranks = ca_meta["base"]
    matched_thr = float(ca_meta["matched_threshold"])
    tr_shift = joblib.load(tr.OUT / f"fold{s}_9.joblib")["shift"]
    ctrl_meta = json.loads((ROOT / f"results/controls_v1/fold{s}.json").read_text(encoding="utf-8"))
    b64_meta = json.loads((b64.OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    b64_model = joblib.load(b64.OUT / f"fold{s}.joblib")

    f11_meta = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f11_mod = joblib.load(F11_OUT / f"fold{s}.joblib")["seed_models"][218]
    f11_anc = f11_meta["anchors"]
    f11_cfg = F11_CFG_TUPLES[f11_meta["representative"]]

    f14_meta = json.loads((F14_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f14_mod = joblib.load(F14_OUT / f"fold{s}.joblib")["seed_models"][218]
    f14_cfg_d = f14_meta["config"]
    f14_cfg = (
        f14_meta["representative"],
        float(f14_cfg_d["w_db"]),
        float(f14_cfg_d["lam"]),
        f14_cfg_d["gate_kind"],
        float(f14_cfg_d["gate_thr"]),
        float(f14_cfg_d["tau"]),
    )

    f12_meta = json.loads((F12_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f12_ckpt = torch.load(F12_OUT / f"fold{s}.pt", map_location="cpu", weights_only=False)[218]
    f12_cfg = f12_meta["config"]

    # Precompute 512 post-warmup indices (window indices >= 8 inside first sequences)
    ix_all, a9_all, t9_all = histories_by_seq(g, t, rows, seq_ids, 9)
    sl_n = 512
    idx_batch = ix_all[:sl_n]
    g_raw = g[:sl_n + 20]
    t_raw = t[:sl_n + 20]
    # Window inputs corresponding to idx_batch (shape 512, 5, 6 and lookback a9 shape 512, 9, 6)
    g5_b = g[idx_batch]
    t5_b = t[idx_batch]
    a9_b = a9_all[:sl_n]
    t9_b = t9_all[:sl_n]
    mh_all = causal_multihorizon_by_seq(g, t, rows, seq_ids, ix_all)
    mh_b = mh_all[:sl_n]

    def _bench(fn, n_warm=8, n_rep=30, batch_sz=1, cuda_sync=False):
        for _ in range(n_warm):
            fn()
        if cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_s = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            if cuda_sync and torch.cuda.is_available():
                torch.cuda.synchronize()
            times_s.append(time.perf_counter() - t0)
        med_ms = float(np.median(times_s) * 1000.0 / batch_sz)
        iqr_ms = float((np.percentile(times_s, 75) - np.percentile(times_s, 25)) * 1000.0 / batch_sz)
        return med_ms, iqr_ms

    def _run_geom(g_in, t_in):
        _, _, _, _, _, ord_u8 = compute_base_gps_inputs(g_in, t_in, offset, base_ranks)
        return ord_u8[:, :5]

    def _run_gps(g_in, t_in, a9_in, t9_in):
        _, _, _, x_short, order_i64, ord_u8 = compute_base_gps_inputs(g_in, t_in, offset, base_ranks)
        more9, shift9 = tr.trajectory(a9_in, t9_in)
        x_long = np.column_stack((x_short, more9)).astype("f")
        opts_tr = tr.menu(order_i64, base_ranks, shift9)
        j = cv1.choose(tr_shift.predict(x_long), matched_thr)
        gps_base = opts_tr[np.arange(len(x_long)), j]
        return ord_u8, x_long, gps_base

    def _run_ctrl(g_in, t_in, a9_in, t9_in):
        ord_u8, _, gps_base = _run_gps(g_in, t_in, a9_in, t9_in)
        c1_bm = int(ctrl_meta["const_rescue_1"]["beam"])
        c1_sl = int(ctrl_meta["const_rescue_1"]["slot"])
        out = gps_base.copy()
        m = ~(ord_u8 == c1_bm).any(1)
        out[m, c1_sl] = c1_bm
        return out

    def _run_b64(g_in, t_in, a9_in, t9_in):
        ord_u8, x_long, gps_base = _run_gps(g_in, t_in, a9_in, t9_in)
        opts_b64 = b64.generate(ord_u8, gps_base, b64_meta["fixed"])
        pred = b64_model.predict(features_b64(x_long, ord_u8, gps_base))[:, 1:]
        valid = (opts_b64 != gps_base[:, None, :]).any(2)
        sc = np.where(valid, pred, -np.inf)
        j = sc.argmax(1)
        r = np.arange(len(gps_base))
        return np.where((sc[r, j] > 0.005)[:, None], opts_b64[r, j], gps_base)

    def _run_f11(g_in, t_in, a9_in, t9_in):
        ord_u8, x_long, gps_base = _run_gps(g_in, t_in, a9_in, t9_in)
        xv = features_b64(x_long, ord_u8, gps_base)
        comp = predict_f11_components(f11_mod, xv)
        return decode_f11(comp, f11_cfg, ord_u8, gps_base, f11_anc)

    def _run_f14(g_in, t_in, a9_in, t9_in):
        ord_u8, x_long, gps_base = _run_gps(g_in, t_in, a9_in, t9_in)
        xv = features_b64(x_long, ord_u8, gps_base)
        bcomp = predict_f11_components(f11_mod, xv)
        dcomp = predict_f14_components(f14_mod, xv)
        return decode_f14(bcomp, dcomp, f14_cfg, ord_u8, gps_base, f11_anc)

    def _make_f12_runner(dev):
        net = PanelMixNet(
            ctx_in=int(f12_ckpt["ctx_in"]), beam_in=16, n_modes=16, use_codebook=bool(f12_ckpt["use_codebook"])
        ).to(dev)
        net.load_state_dict(f12_ckpt["state"])
        net.eval()
        use_bf16 = (dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported())

        def _fn(g_in, t_in, a9_in, t9_in, mh_in):
            ord_u8, x_long, gps_base = _run_gps(g_in, t_in, a9_in, t9_in)
            xv = np.column_stack((features_b64(x_long, ord_u8, gps_base), mh_in)).astype(np.float32)
            g_ev = ((xv - f12_ckpt["mean"]) / f12_ckpt["std"]).astype(np.float32)
            b_ev = build_beam_features(ord_u8, gps_base)
            with torch.no_grad():
                xb = torch.from_numpy(b_ev).to(dev)
                xg = torch.from_numpy(g_ev).to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pi_l, z_m, gh = net(xb, xg)
                pr = dict(pi=F.softmax(pi_l.float(), dim=-1), P=torch.sigmoid(z_m.float()), gap_hat=gh.float())
            return decode_panelmix_choices(
                pr, gps_base, f12_cfg["mode"], float(f12_cfg["beta"]), float(f12_cfg["margin"]), dev
            )
        return _fn, net

    # Footprint & parameter counts for 1 deployed seed (seed 218)
    gps_nodes = _count_tree_params(tr_shift)
    b64_nodes = _count_tree_params(b64_model)
    f11_nodes = (
        sum(_count_tree_params(m) for m in f11_mod["hgb_loss"])
        + sum(_count_tree_params(m) for m in f11_mod["hgb_resc"])
        + _count_tree_params(f11_mod["et_loss"])
        + _count_tree_params(f11_mod["et_resc"])
        + _count_tree_params(f11_mod["et_excl"])
    )
    f14_own_nodes = (
        sum(_count_tree_params(m) for m in f14_mod["hgb_loss"])
        + sum(_count_tree_params(m) for m in f14_mod["hgb_resc"])
        + _count_tree_params(f14_mod["et_loss"])
        + _count_tree_params(f14_mod["et_resc"])
        + _count_tree_params(f14_mod["et_k64_db"])
    )

    gps_mb = _serialized_mb(tr_shift)
    b64_mb = _serialized_mb(b64_model) + gps_mb
    f11_mb = _serialized_mb(f11_mod) + gps_mb
    f14_mb = _serialized_mb(f14_mod) + f11_mb

    f12_cuda_fn, net_cuda = _make_f12_runner(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    f12_cpu_fn, net_cpu = _make_f12_runner(torch.device("cpu"))
    f12_params = int(sum(p.numel() for p in net_cpu.parameters()))
    buf_pt = io.BytesIO()
    torch.save(f12_ckpt, buf_pt)
    f12_mb = len(buf_pt.getvalue()) / (1024.0 * 1024.0) + gps_mb

    specs = [
        ("geometry_contiguous", "CPU", "GPS only", 0, 0.0,
         lambda: _run_geom(g5_b[:1], t5_b[:1]), lambda: _run_geom(g5_b, t5_b), False),
        ("gps_shift9", "CPU", "GPS only", gps_nodes, gps_mb,
         lambda: _run_gps(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1]),
         lambda: _run_gps(g5_b, t5_b, a9_b, t9_b), False),
        ("const_rescue_1", "CPU", "GPS only", gps_nodes + 1, gps_mb,
         lambda: _run_ctrl(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1]),
         lambda: _run_ctrl(g5_b, t5_b, a9_b, t9_b), False),
        ("beyond64_primary", "CPU", "GPS only", gps_nodes + b64_nodes, b64_mb,
         lambda: _run_b64(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1]),
         lambda: _run_b64(g5_b, t5_b, a9_b, t9_b), False),
        ("f11_synthesis_hgb_panel_slot", "CPU", "GPS only", gps_nodes + f11_nodes, f11_mb,
         lambda: _run_f11(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1]),
         lambda: _run_f11(g5_b, t5_b, a9_b, t9_b), False),
        ("f14_power_aware_f11", "CPU", "GPS only", gps_nodes + f11_nodes + f14_own_nodes, f14_mb,
         lambda: _run_f14(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1]),
         lambda: _run_f14(g5_b, t5_b, a9_b, t9_b), False),
        ("f12_gpu_neural_setcover_cuda", "RTX 4060 GPU", "GPS (+RGB S38)", f12_params, f12_mb,
         lambda: f12_cuda_fn(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1], mh_b[:1]),
         lambda: f12_cuda_fn(g5_b, t5_b, a9_b, t9_b, mh_b), True),
        ("f12_gpu_neural_setcover_cpu", "CPU", "GPS (+RGB S38)", f12_params, f12_mb,
         lambda: f12_cpu_fn(g5_b[:1], t5_b[:1], a9_b[:1], t9_b[:1], mh_b[:1]),
         lambda: f12_cpu_fn(g5_b, t5_b, a9_b, t9_b, mh_b), False),
    ]

    lat_rows = []
    for name, hw, sensors, nodes_or_params, mb, fn1, fn512, is_cuda in specs:
        b1_ms, b1_iqr = _bench(fn1, n_warm=8, n_rep=25, batch_sz=1, cuda_sync=is_cuda)
        b512_ms, b512_iqr = _bench(fn512, n_warm=3, n_rep=8, batch_sz=sl_n, cuda_sync=is_cuda)
        lat_rows.append(dict(
            method=name, hardware=hw, sensors=sensors,
            tree_nodes_or_params=nodes_or_params, serialized_mb_1seed=round(mb, 2),
            latency_b1_ms=round(b1_ms, 3), latency_b1_iqr_ms=round(b1_iqr, 3),
            latency_b512_ms_per_win=round(b512_ms, 4), latency_b512_iqr_ms=round(b512_iqr, 4),
        ))
        print(f"Latency [{name} | {hw}]: B=1 -> {b1_ms:.2f} ms/win | B=512 -> {b512_ms:.4f} ms/win | {mb:.2f} MB", flush=True)

    df_lat = pd.DataFrame(lat_rows)
    df_lat.to_csv(OUT_DIR / "inference_latency.csv", index=False)

    env = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor(),
        cpu_count=int(pd.Series([1]).index.size) if False else int(__import__("os").cpu_count() or 0),
        sklearn=sklearn.__version__,
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        joblib_batch_n=sl_n,
        note="Fold-36 single-seed (seed=218) deployed pipeline inference benchmarked end-to-end from raw (gps, times).",
    )
    atomic_write_text(OUT_DIR / "hardware_env.json", json.dumps(env, indent=2) + "\n")

    # Emit Table 5 LaTeX
    tab_lbls = {
        "geometry_contiguous": r"Geometry (top-5)",
        "gps_shift9": r"GPS ($\text{shift}_9$)",
        "const_rescue_1": r"Constant-beam control",
        "beyond64_primary": r"Beyond-$K_{64}$ primary",
        "f11_synthesis_hgb_panel_slot": r"F11 (binary synth.)",
        "f14_power_aware_f11": r"\textbf{F14 (power-aware, champ.)}",
        "f12_gpu_neural_setcover_cuda": r"F12 (GPU PanelMixNet, CUDA)",
        "f12_gpu_neural_setcover_cpu": r"F12 (PanelMixNet, CPU)",
    }
    test_sum = pd.read_csv(OUT_DIR / "test_summary.csv").set_index("method")
    t5_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Measured Single-Seed Inference Latency ($B=1$ online and $B=512$ batched), Model Footprint, and Locked Test Performance.}",
        r"\label{tab:complexity_latency}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Sensor / Dev.} & \textbf{Size (MB)} & \textbf{$B{=}1$ (ms)} & \textbf{Batch (ms)} & \textbf{3 dB} & \textbf{APL} \\",
        r"\midrule",
    ]
    for _, r in df_lat.iterrows():
        m_key = r["method"].replace("_cuda", "").replace("_cpu", "")
        ts_r = test_sum.loc[m_key]
        dev_str = "GPU" if "GPU" in r["hardware"] else "CPU"
        sens_short = "GPS" if r["sensors"] == "GPS only" else "GPS+RGB*"
        t5_lines.append(
            f"{tab_lbls[r['method']]} & {sens_short} / {dev_str} & "
            f"{r['serialized_mb_1seed']:.2f} & {r['latency_b1_ms']:.2f} & {r['latency_b512_ms_per_win']:.3f} & "
            f"{ts_r['hit_3db']:.2f} & {ts_r['apl_db']:.3f} \\\\"
        )
    t5_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / "tab5_complexity_latency.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")
    return df_lat


# ---------------------------------------------------------------------------
# Analysis C: Scenario 38 Physical Failure-Mode & Kinematics Diagnostics
# ---------------------------------------------------------------------------

def _window_kinematics(g: np.ndarray, t: np.ndarray):
    _, _, ctx = observed_geometry(g[:, :, :2], g[:, :, 3:5], t)
    speed1 = ctx[:, 4].astype(np.float64)
    speed2 = ctx[:, 5].astype(np.float64)
    coslat = np.cos(np.deg2rad(g[:, -1, 0]))
    d_latlon = np.deg2rad(g[:, -1, :2] - g[:, -1, 3:5])
    dist_m = np.hypot(d_latlon[:, 1] * 6371000.0 * coslat, d_latlon[:, 0] * 6371000.0)
    hdop_mean = 0.5 * (g[:, -1, 2] + g[:, -1, 5])

    # Angular turn rate over the observed 5-sample GPS trajectory
    v_seg = np.diff(np.deg2rad(g[:, :, :2]), axis=1)
    v_seg[:, :, 1] *= coslat[:, None]
    dt_seg = np.diff(t, axis=1)
    ang_seg = np.arctan2(v_seg[:, :, 0], v_seg[:, :, 1])
    turn_rate = np.abs(wrap(ang_seg[:, -1] - ang_seg[:, 0])) / np.maximum(t[:, -1] - t[:, 0], 1e-4)
    return speed1, speed2, dist_m, turn_rate, hdop_mean


def run_s38_physical_diagnostics():
    scen_rows = []
    s38_bucket_rows = []
    s38_quintiles = []

    for s in SCENARIOS:
        with np.load(LOCKED_DATA_DIR / f"test_{s}.npz") as fd:
            g, t, rows, p, seq_ids = fd["gps"], fd["times"], fd["rows"], fd["profiles"], fd["seq_index"]
        ca_meta = json.loads((tr.PRIOR / f"fold{s}.json").read_text(encoding="utf-8"))
        _, _, _, _, _, order = compute_base_gps_inputs(g, t, int(ca_meta["offset"]), ca_meta["base"])
        speed1, speed2, dist_m, turn_rate, hdop = _window_kinematics(g, t)

        pmax = p.max(1)
        best_beam = p.argmax(1)
        cross_panel = (best_beam // 64) != (order[:, 0].astype(int) // 64)
        k64_excl = (pmax - np.take_along_axis(p, order, 1).max(1)) > 3.0

        row_ix = np.arange(len(p))[:, None]
        with np.load(OUT_DIR / f"choices_test_{s}.npz") as fc:
            gap_gps = pmax - p[row_ix, fc["gps_shift9"]].max(1)
            gap_ora = pmax - p[row_ix, fc["oracle_173action_ceiling_diag"]].max(1)
            gaps_f14 = [pmax - p[row_ix, fc[f"f14_power_aware_f11_seed{sd}"]].max(1) for sd in SEEDS]

        f14_3db = float(np.mean([100.0 * (gf <= 3.0).mean() for gf in gaps_f14]))
        f14_apl = float(np.mean([gf.mean(dtype="d") for gf in gaps_f14]))
        f14_sev = float(np.mean([100.0 * (gf > 10.0).mean() for gf in gaps_f14]))
        f14_rescue = float(np.mean([100.0 * ((gf <= 3.0) & k64_excl).sum() / max(1, int(k64_excl.sum())) for gf in gaps_f14]))

        scen_rows.append(dict(
            scenario=s,
            n_windows=len(p),
            speed1_mean_mps=float(speed1.mean()),
            speed1_p90_mps=float(np.percentile(speed1, 90)),
            rel_speed_mean_mps=float(np.abs(speed1 - speed2).mean()),
            dist_median_m=float(np.median(dist_m)),
            dist_p90_m=float(np.percentile(dist_m, 90)),
            turn_rate_p90_rad_s=float(np.percentile(turn_rate, 90)),
            hdop_mean=float(hdop.mean()),
            cross_panel_pct=100.0 * float(cross_panel.mean()),
            k64_excl_pct=100.0 * float(k64_excl.mean()),
            gps_3db=100.0 * float((gap_gps <= 3.0).mean()),
            gps_apl_db=float(gap_gps.mean(dtype="d")),
            f14_3db=f14_3db,
            f14_apl_db=f14_apl,
            f14_sev10_pct=f14_sev,
            f14_k64_rescue_pct=f14_rescue,
            oracle_3db=100.0 * float((gap_ora <= 3.0).mean()),
            oracle_apl_db=float(gap_ora.mean(dtype="d")),
        ))

        if s == 38:
            # Compute causal predicted exclusion probability `ex` from frozen F11 seed 218 on S38 post-warmup
            ix, a9, t9 = histories_by_seq(g, t, rows, seq_ids, 9)
            _, _, _, x_short, _, ord_u8 = compute_base_gps_inputs(g, t, int(ca_meta["offset"]), ca_meta["base"])
            more9, _ = tr.trajectory(a9, t9)
            x_long = np.column_stack((x_short[ix], more9)).astype("f")
            with np.load(OUT_DIR / "choices_test_38.npz") as fc38:
                gps_base38 = fc38["gps_shift9"]
                f14_218 = fc38["f14_power_aware_f11_seed218"]
            xv38 = features_b64(x_long, ord_u8[ix], gps_base38[ix])
            f11_mod38 = joblib.load(F11_OUT / "fold38.joblib")["seed_models"][218]
            ex38 = f11_mod38["et_excl"].predict(xv38).astype(np.float64)

            gap38 = (pmax - p[row_ix, f14_218].max(1))[ix]
            cp_ix = cross_panel[ix]
            excl_ix = k64_excl[ix]
            sp1_ix, dist_ix, tr_ix, hdop_ix = speed1[ix], dist_m[ix], turn_rate[ix], hdop[ix]

            buckets = [
                ("Hit (<=3 dB)", gap38 <= 3.0),
                ("Moderate (3-10 dB)", (gap38 > 3.0) & (gap38 <= 10.0)),
                ("Severe (>10 dB)", gap38 > 10.0),
            ]
            for b_lbl, mask in buckets:
                s38_bucket_rows.append(dict(
                    bucket=b_lbl,
                    count=int(mask.sum()),
                    share_pct=100.0 * float(mask.mean()),
                    speed1_mean=float(sp1_ix[mask].mean()),
                    dist_median_m=float(np.median(dist_ix[mask])),
                    turn_p90_rad_s=float(np.percentile(tr_ix[mask], 90)),
                    hdop_mean=float(hdop_ix[mask].mean()),
                    cross_panel_pct=100.0 * float(cp_ix[mask].mean()),
                    k64_excl_pct=100.0 * float(excl_ix[mask].mean()),
                    pred_excl_mean=float(ex38[mask].mean()),
                ))

            q_bins = pd.qcut(ex38, q=5, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"])
            for q_lbl in ["Q1 (Lowest)", "Q2", "Q3", "Q4", "Q5 (Highest)"]:
                m = np.asarray(q_bins == q_lbl)
                s38_quintiles.append(dict(
                    quintile=q_lbl,
                    n=int(m.sum()),
                    pred_excl_mean=float(ex38[m].mean()),
                    true_excl_pct=100.0 * float(excl_ix[m].mean()),
                    miss_3db_pct=100.0 * float((gap38[m] > 3.0).mean()),
                    sev_10db_pct=100.0 * float((gap38[m] > 10.0).mean()),
                    apl_db=float(gap38[m].mean(dtype="d")),
                ))

    df_kin = pd.DataFrame(scen_rows)
    df_kin.to_csv(OUT_DIR / "scenario_kinematics_diagnostics.csv", index=False)
    df_bkt = pd.DataFrame(s38_bucket_rows)
    df_bkt.to_csv(OUT_DIR / "s38_error_buckets.csv", index=False)
    df_q = pd.DataFrame(s38_quintiles)
    df_q.to_csv(OUT_DIR / "s38_risk_quintiles.csv", index=False)

    # Plot Fig 6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95))
    xs = np.arange(len(SCENARIOS))
    w = 0.25
    ax1.bar(xs - w, df_kin["cross_panel_pct"], width=w, color=COLORS["k64"], label="Cross-Panel Mismatch (%)")
    ax1.bar(xs, df_kin["k64_excl_pct"], width=w, color=COLORS["geom"], label=r"$K_{64}$ Exclusion Rate (%)")
    ax1.bar(xs + w, df_kin["f14_sev10_pct"], width=w, color=COLORS["f14"], label="F14 Severe >10 dB (%)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"S{int(v)}" for v in df_kin["scenario"]])
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Percentage of Locked Test Windows (%)")
    ax1.set_title("(a) Physical Cross-Panel Mismatch & Outage by Scenario")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)

    xq = np.arange(len(df_q))
    ax2.plot(xq, df_q["miss_3db_pct"], marker="o", color=COLORS["f11"], linewidth=1.8, label="Observed >3 dB Miss (%)")
    ax2.plot(xq, df_q["true_excl_pct"], marker="s", linestyle="--", color=COLORS["geom"], linewidth=1.5, label=r"True $K_{64}$ Exclusion (%)")
    ax2.plot(xq, df_q["sev_10db_pct"], marker="^", color=COLORS["f12"], linewidth=1.6, label="Observed >10 dB Severe (%)")
    ax2.set_xticks(xq)
    ax2.set_xticklabels(["Q1\n(Low)", "Q2", "Q3", "Q4", "Q5\n(High)"])
    ax2.set_ylim(0, 86)
    ax2.set_xlabel(r"S38 Risk Quintile by Causal $\hat{P}(\mathrm{excl}\mid x)$")
    ax2.set_ylabel("Empirical Rate in S38 Test (%)")
    ax2.set_title("(b) S38 Outage Stratification by Predicted Exclusion Risk")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)

    fig.tight_layout()
    save_fig(fig, "fig6_s38_diagnostics")
    return df_kin, df_bkt, df_q


def main():
    print("=== Running Analysis A: Spectral Efficiency & Probing Overhead ===", flush=True)
    df_se, df_fr = run_spectral_efficiency_analysis()
    print("=== Running Analysis B: Real Measured Latency & Footprint ===", flush=True)
    df_lat = run_latency_and_footprint()
    print("=== Running Analysis C: Scenario 38 Physical Failure Diagnostics ===", flush=True)
    df_kin, df_bkt, df_q = run_s38_physical_diagnostics()

    print("\n--- Spectral Efficiency @ gamma0=15 dB, Tf=20 ms (K=5 vs K=256) ---")
    sub_se = df_se[(df_se["snr_db"] == 14) | (df_se["snr_db"] == 16)]
    print(df_se[df_se["snr_db"] == 16][["method", "k_probes", "raw_se_bps_hz", "eff_se_bps_hz"]].round(4).to_string(index=False))
    print("\n--- Scenario Kinematics Diagnostics (Locked Test) ---")
    print(df_kin[["scenario", "speed1_mean_mps", "dist_median_m", "cross_panel_pct", "k64_excl_pct", "gps_apl_db", "f14_apl_db", "oracle_3db"]].round(2).to_string(index=False))
    print("\n--- S38 Quintile Risk Stratification ---")
    print(df_q.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
