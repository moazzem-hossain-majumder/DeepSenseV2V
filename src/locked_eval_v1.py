"""Locked one-shot confirmatory evaluation on held-out calib and test splits (paper/LOCKED_EVAL_PROTOCOL_V1.md)."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.functional import adaptive_avg_pool2d
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from PIL import Image

from src import context_v1 as cv1
from src import trajectory_v1 as tr
from src import beyond64 as b64
from src import temporal_rgb as trgb
from src.beyond64 import c, features as features_b64
from src.conservative_geometry import observed_geometry, wrap
from src.dev_export import read_power
from src.simple_controls_v1 import apply_single_beam
from src.study_v2_common import (
    ROOT,
    SEEDS,
    atomic_write_text,
    update_status,
)
from src.study_v2_families import build_rgb_cache, _f05_extract_rgb_for_bundle
from src.study_v3_f11 import OUT as F11_OUT, decode_f11, predict_f11_components
from src.study_v3_f12_gpu import (
    OUT as F12_OUT,
    PanelMixNet,
    build_beam_features,
    decode_panelmix_choices,
)
from src.study_v3_f14_power import OUT as F14_OUT, decode_f14, predict_f14_components
from src.study_v4_f15 import OUT as F15_OUT, decode_f15
from src.study_v3_f11 import f11_build_action_sets

SCENARIOS = (36, 37, 38, 39)
PUB_CACHE = ROOT / "data/processed/publication_v1"
LOCKED_DATA_DIR = ROOT / "data/processed/locked_eval_v1"
OUT_DIR = ROOT / "results/locked_eval_v1"
PROTOCOL_PATH = ROOT / "paper/LOCKED_EVAL_PROTOCOL_V1.md"

METHODS_ORDER = [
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

F11_CFG_TUPLES = {
    "hgb_panel_bal_lam15": ("hgb_panel_bal_lam15", "hgb", 1.5, 0.010, None),
    "hgb_panel_bal_lam20": ("hgb_panel_bal_lam20", "hgb", 2.0, 0.015, None),
    "et_panel_bal_lam15": ("et_panel_bal_lam15", "et", 1.5, 0.010, None),
    "blend_hgb_et_lam15": ("blend_hgb_et_lam15", "blend", 1.5, 0.010, None),
    "blend_hgb_et_lam20": ("blend_hgb_et_lam20", "blend", 2.0, 0.015, None),
    "blend_gated_g15": ("blend_gated_g15", "blend", 1.5, 0.005, 0.15),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_checkpoints() -> dict:
    """Verify freeze.json + fold{s}.json + weights SHA-256 digests across all pre-registered models."""
    digests = {}

    def _chk(dir_path: Path, name: str, suffix: str = ".joblib", check_freeze: bool = True):
        if check_freeze:
            fr_path = dir_path / "freeze.json"
            fr = json.loads(fr_path.read_text(encoding="utf-8"))
            folds = fr["folds"] if "folds" in fr else fr
            digests[f"{name}_freeze"] = sha256_file(fr_path)
        for s in SCENARIOS:
            if suffix == "_9.joblib":
                jp = dir_path / f"fold{s}_9.json"
                wp = dir_path / f"fold{s}_9.joblib"
                j = json.loads(jp.read_text(encoding="utf-8"))
                assert sha256_file(jp) == folds[jp.name], f"Freeze mismatch {jp}"
                assert sha256_file(wp) == j["sha256"], f"Weight mismatch {wp}"
                digests[f"{name}_fold{s}"] = j["sha256"]
            elif suffix == ".json_only":
                jp = dir_path / f"fold{s}.json"
                assert sha256_file(jp) == folds[str(s)], f"Freeze mismatch {jp}"
                digests[f"{name}_fold{s}"] = folds[str(s)]
            else:
                jp = dir_path / f"fold{s}.json"
                wp = dir_path / f"fold{s}{suffix}"
                j = json.loads(jp.read_text(encoding="utf-8"))
                if check_freeze:
                    assert sha256_file(jp) == folds[str(s)], f"Freeze mismatch {jp}"
                assert sha256_file(wp) == j["sha256"], f"Weight mismatch {wp}"
                digests[f"{name}_fold{s}"] = j["sha256"]

    _chk(tr.PRIOR, "context_ablation_v1", ".joblib", check_freeze=True)
    _chk(tr.OUT, "trajectory_v1", "_9.joblib", check_freeze=True)
    _chk(ROOT / "results/controls_v1", "controls_v1", ".json_only", check_freeze=True)
    _chk(b64.OUT, "beyond64_v1", ".joblib", check_freeze=True)
    _chk(F11_OUT, "f11", ".joblib", check_freeze=True)
    _chk(F12_OUT, "f12", ".pt", check_freeze=True)
    _chk(F14_OUT, "f14", ".joblib", check_freeze=True)
    _chk(F15_OUT, "f15", ".joblib", check_freeze=True)
    return digests


def compute_pos_in_seq(seq_ids: np.ndarray) -> np.ndarray:
    """Compute 0-based position within each contiguous seq_index block."""
    pos = np.zeros(len(seq_ids), dtype=np.int32)
    cur_seq = None
    k = 0
    for i, sq in enumerate(seq_ids):
        if sq != cur_seq:
            cur_seq = sq
            k = 0
        pos[i] = k
        k += 1
    return pos


def histories_by_seq(g: np.ndarray, t: np.ndarray, rows: np.ndarray, seq_ids: np.ndarray, k: int):
    """Sequence-boundary-safe causal lookback windows (handles both 187 and 186 sequence lengths)."""
    assert k in tr.LENGTHS
    assert np.all(np.diff(rows, axis=1) == 2)
    pos = compute_pos_in_seq(seq_ids)
    # Verify +1 window progression within each sequence
    same_seq = seq_ids[1:] == seq_ids[:-1]
    assert np.all(rows[1:, -1][same_seq] - rows[:-1, -1][same_seq] == 1)

    extra = 2 * (k - 5)
    ix = np.flatnonzero(pos >= extra)
    old = ix[:, None] - np.arange(extra, 0, -2)
    assert np.all(seq_ids[old] == seq_ids[ix, None])
    assert np.all(rows[old, 0] == rows[ix, :1] - np.arange(extra, 0, -2))
    a = np.concatenate((g[old, 0], g[ix]), axis=1)
    times = np.concatenate((t[old, 0], t[ix]), axis=1)
    assert np.all(np.diff(times, axis=1) > 0)
    return ix, a, times


def causal_multihorizon_by_seq(
    raw_gps: np.ndarray, raw_times: np.ndarray, raw_rows: np.ndarray, seq_ids: np.ndarray, ix_s: np.ndarray
) -> np.ndarray:
    """Sequence-boundary-safe counterpart to study_v2_families.causal_multihorizon_features."""
    pos = compute_pos_in_seq(seq_ids)
    ix9, g9, t9 = histories_by_seq(raw_gps, raw_times, raw_rows, seq_ids, 9)
    _, sh16_all = tr.trajectory(g9, t9)
    pos_9 = np.searchsorted(ix9, ix_s)
    np.testing.assert_array_equal(ix9[pos_9], ix_s)

    ix13, g13, t13 = histories_by_seq(raw_gps, raw_times, raw_rows, seq_ids, 13)
    pos_13 = np.searchsorted(ix13, ix_s)
    has_24 = (pos_13 < len(ix13)) & (ix13[np.minimum(pos_13, len(ix13) - 1)] == ix_s)

    def _fit_vel_angle(g_hist, t_hist):
        dt = t_hist - t_hist.mean(1, keepdims=True)
        xy = g_hist[:, :, [0, 1, 3, 4]]
        delta = xy - xy[:, -1:]
        vel = (delta * dt[:, :, None]).sum(1) / (dt ** 2).sum(1)[:, None]
        rel = xy[:, -1, :2] - xy[:, -1, 2:] + 0.5 * (vel[:, :2] - vel[:, 2:])
        head = np.arctan2(vel[:, 0], vel[:, 1])
        bear = np.arctan2(rel[:, 0], rel[:, 1])
        rng = np.linalg.norm(xy[:, :, :2] - xy[:, :, 2:], axis=2)
        rtrend = (rng[:, -1] - rng[:, 0]) * 111195.0 / np.maximum(t_hist[:, -1] - t_hist[:, 0], 1e-4)
        return head, head - bear, np.linalg.norm(vel[:, :2], axis=1) * 111195.0, rtrend

    h08, a08, sp08, _ = _fit_vel_angle(raw_gps[ix_s], raw_times[ix_s])
    h16, a16, sp16, rt16 = _fit_vel_angle(g9[pos_9], t9[pos_9])

    h24, a24, rt24 = h16.copy(), a16.copy(), rt16.copy()
    if has_24.any():
        p24 = pos_13[has_24]
        h24_sub, a24_sub, _, rt24_sub = _fit_vel_angle(g13[p24], t13[p24])
        h24[has_24], a24[has_24], rt24[has_24] = h24_sub, a24_sub, rt24_sub

    # Causal 5-step rolling std of sh16 within each sequence (zero crossing across sequence breaks)
    sh_full = np.zeros(len(raw_gps), dtype=np.float64)
    sh_full[ix9] = sh16_all
    roll_std_full = np.zeros(len(raw_gps), dtype=np.float64)
    for idx_i in ix9:
        p_cur = int(pos[idx_i])
        back = min(4, p_cur - 8)
        roll_std_full[idx_i] = sh_full[idx_i - back:idx_i + 1].std()
    r_std_s = roll_std_full[ix_s]

    d08_16 = h08 - h16
    d16_24 = a16 - a24
    feats_s = np.column_stack((
        np.sin(d08_16), np.cos(d08_16),
        np.sin(d16_24), np.cos(d16_24),
        sp08 - sp16,
        rt24,
        r_std_s,
    )).astype(np.float32)
    assert np.isfinite(feats_s).all()
    return feats_s


def causal_sequence_ema_by_seq(scores: np.ndarray, seq_ids: np.ndarray, ix: np.ndarray, alpha: float) -> np.ndarray:
    """Sequence-boundary-safe causal EMA (exact match to study_v2_families.causal_sequence_ema when seq contiguous)."""
    if alpha >= 0.9999:
        return scores.copy()
    out = np.empty_like(scores, dtype=np.float64)
    sq_ix = seq_ids[ix]
    prev_sq = None
    prev_i = -2
    state = None
    for j in range(len(ix)):
        cur_i = int(ix[j])
        cur_sq = sq_ix[j]
        if cur_sq != prev_sq or cur_i != prev_i + 1:
            state = scores[j].astype(np.float64).copy()
        else:
            state = alpha * scores[j] + (1.0 - alpha) * state
        out[j] = state
        prev_sq = cur_sq
        prev_i = cur_i
    return out


def compute_base_gps_inputs(g: np.ndarray, t: np.ndarray, offset: int, base_ranks: list[int]):
    """Compute exact 16-dim base features, distance-rank matrix, context_v1 z, and geometry order from raw (gps, times)."""
    a, b, ctx = observed_geometry(g[:, :, :2], g[:, :, 3:5], t)
    d = np.abs(wrap(a.astype("f")[:, None] - np.linspace(-np.pi, np.pi, 256))).astype("f")
    x16 = np.column_stack([
        ctx, np.sin(a), np.cos(a), np.sin(b), np.cos(b),
        g[:, -1, [2, 5]], g[:, -1, :2] - g[:, -1, 3:5],
    ]).astype("f")
    z = cv1.context(g, t, x16, d)
    order_i64 = cv1.ranking(d, offset)
    order = order_i64.astype("uint8")
    x_short = np.delete(z, [0, 2], axis=1)
    return d, x16, z, x_short, order_i64, order


def extract_s38_visual_descriptors_from_map(
    frame_idx_to_feat: dict[int, np.ndarray], x_row_idx: np.ndarray, ix_s: np.ndarray
) -> np.ndarray:
    """Build exact 24-dim (12 temporal + 12 static) EfficientNet-B3 descriptors for S38 post-warmup rows."""
    starts = x_row_idx[ix_s, 0]
    arr = np.empty((len(starts), 9, 2, 4, 280), dtype=np.float32)
    offsets = np.arange(-8, 9, 2)
    for row_i, st in enumerate(starts):
        for t_i, off in enumerate(offsets):
            arr[row_i, t_i] = frame_idx_to_feat[int(st) + int(off)].astype(np.float32).reshape(2, 4, 280)
    temporal, static = trgb.describe(arr)
    return np.column_stack((temporal.reshape(len(starts), 12), static.reshape(len(starts), 12))).astype(np.float32)


def run_frozen_models_for_scenario(
    s: int,
    g: np.ndarray,
    t: np.ndarray,
    rows: np.ndarray,
    seq_ids: np.ndarray,
    rgb_s38_fn=None,
    device: torch.device | None = None,
) -> dict:
    """Run all 8 frozen deployable models on raw causal inputs for scenario s without reading profiles."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ca_meta = json.loads((tr.PRIOR / f"fold{s}.json").read_text(encoding="utf-8"))
    ca_models = joblib.load(tr.PRIOR / f"fold{s}.joblib")
    offset = int(ca_meta["offset"])
    base_ranks = ca_meta["base"]

    d, _, _, x_short, order_i64, order = compute_base_gps_inputs(g, t, offset, base_ranks)
    options_ca = cv1.candidates(order_i64, base_ranks)
    ca_pred = ca_models["speeds"].predict(x_short)
    ca_choices_j = cv1.choose(ca_pred, float(ca_meta["matched_threshold"]))
    gps_warmup = options_ca[np.arange(len(g)), ca_choices_j].astype("uint8")

    geometry_picks = order[:, :5].astype("uint8")

    # Trajectory shift_9 (k=9, 1.6s history)
    ix, a9, t9 = histories_by_seq(g, t, rows, seq_ids, 9)
    more9, shift9 = tr.trajectory(a9, t9)
    x_long = np.column_stack((x_short[ix], more9)).astype("f")
    opts_tr = tr.menu(order_i64[ix], base_ranks, shift9)
    tr_models = joblib.load(tr.OUT / f"fold{s}_9.joblib")
    tr_j = cv1.choose(tr_models["shift"].predict(x_long), float(ca_meta["matched_threshold"]))
    gps_shift9 = gps_warmup.copy()
    gps_shift9[ix] = opts_tr[np.arange(len(ix)), tr_j]

    # Simple control: const_rescue_1
    ctrl_meta = json.loads((ROOT / f"results/controls_v1/fold{s}.json").read_text(encoding="utf-8"))
    c1_beam = int(ctrl_meta["const_rescue_1"]["beam"])
    c1_slot = int(ctrl_meta["const_rescue_1"]["slot"])
    const_rescue_1 = gps_shift9.copy()
    pos = compute_pos_in_seq(seq_ids)
    c1_mask = (pos >= 8) & (~(order == c1_beam).any(1))
    const_rescue_1[c1_mask, c1_slot] = c1_beam

    # beyond64_primary
    b64_meta = json.loads((b64.OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    b64_model = joblib.load(b64.OUT / f"fold{s}.joblib")
    opts_b64 = b64.generate(order[ix], gps_shift9[ix], b64_meta["fixed"])
    pred_b64 = b64_model.predict(features_b64(x_long, order[ix], gps_shift9[ix]))[:, 1:]
    valid_b64 = (opts_b64 != gps_shift9[ix, None, :]).any(2)
    scores_b64 = np.where(valid_b64, pred_b64, -np.inf)
    j_b64 = scores_b64.argmax(1)
    r_ix = np.arange(len(ix))
    beyond64_primary = gps_shift9.copy()
    beyond64_primary[ix] = np.where((scores_b64[r_ix, j_b64] > 0.005)[:, None], opts_b64[r_ix, j_b64], gps_shift9[ix])

    # Common base feature matrix for F11 / F14 (29 dims)
    xv_base = features_b64(x_long, order[ix], gps_shift9[ix])
    mh_feats = causal_multihorizon_by_seq(g, t, rows, seq_ids, ix)
    xv_mh = np.column_stack((xv_base, mh_feats)).astype(np.float32)

    # F11 (3 seeds)
    f11_meta = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f11_pack = joblib.load(F11_OUT / f"fold{s}.joblib")
    f11_anc = f11_meta["anchors"]
    f11_cfg = F11_CFG_TUPLES[f11_meta["representative"]]
    f11_picks = {}
    f11_bin_comps = {}
    for sd in SEEDS:
        comp = predict_f11_components(f11_pack["seed_models"][sd], xv_base)
        f11_bin_comps[sd] = comp
        full = gps_shift9.copy()
        full[ix] = decode_f11(comp, f11_cfg, order[ix], gps_shift9[ix], f11_anc)
        f11_picks[sd] = full

    # F14 (3 seeds, reuses f11_bin_comps & f11_anc)
    f14_meta = json.loads((F14_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f14_pack = joblib.load(F14_OUT / f"fold{s}.joblib")
    f14_cfg_d = f14_meta["config"]
    f14_cfg = (
        f14_meta["representative"],
        float(f14_cfg_d["w_db"]),
        float(f14_cfg_d["lam"]),
        f14_cfg_d["gate_kind"],
        float(f14_cfg_d["gate_thr"]),
        float(f14_cfg_d["tau"]),
    )
    f14_picks = {}
    for sd in SEEDS:
        db_comp = predict_f14_components(f14_pack["seed_models"][sd], xv_base)
        full = gps_shift9.copy()
        full[ix] = decode_f14(f11_bin_comps[sd], db_comp, f14_cfg, order[ix], gps_shift9[ix], f11_anc)
        f14_picks[sd] = full

    # F15 (3 seeds, uses xv_mh + power anchors)
    f15_meta = json.loads((F15_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f15_pack = joblib.load(F15_OUT / f"fold{s}.joblib")
    f15_anc = f15_meta["anchors"]
    f15_cfg_d = f15_meta["config"]
    f15_cfg = (
        f15_meta["representative"],
        float(f15_cfg_d["w_db"]),
        float(f15_cfg_d["lam"]),
        f15_cfg_d["gate_kind"],
        float(f15_cfg_d["gate_thr"]),
        float(f15_cfg_d["ema_alpha"]),
    )
    f15_picks = {}
    seq_ix_full = seq_ids
    for sd in SEEDS:
        bcomp = predict_f11_components(f15_pack["seed_models"][sd]["bmod"], xv_mh)
        dcomp = predict_f14_components(f15_pack["seed_models"][sd]["dmod"], xv_mh)
        opts_15 = f11_build_action_sets(order[ix], gps_shift9[ix], f15_anc)
        from src.study_v3_f11 import score_action_matrix
        from src.study_v2_families import choose_from_scores
        from src.study_v3_f14_power import CAP_DB

        bin_mat = score_action_matrix(bcomp, "blend", order[ix], gps_shift9[ix], f15_anc, lam=1.5)
        db_proxy = dict(hl=dcomp["hl_db"], hr=dcomp["hr_db"], el=dcomp["el_db"], er=dcomp["er_db"])
        db_mat = score_action_matrix(db_proxy, "blend", order[ix], gps_shift9[ix], f15_anc, lam=f15_cfg[2]) / CAP_DB
        joint = (1.0 - f15_cfg[1]) * bin_mat + f15_cfg[1] * db_mat
        if f15_cfg[5] < 0.999:
            joint = causal_sequence_ema_by_seq(joint, seq_ix_full, ix, f15_cfg[5])
        cand = choose_from_scores(joint, opts_15, gps_shift9[ix], 0.005)
        gate = (bcomp["ex"] > f15_cfg[4]) if f15_cfg[3] == "excl" else (dcomp["k64_db"] > f15_cfg[4])
        full = gps_shift9.copy()
        full[ix] = np.where(gate[:, None], cand, gps_shift9[ix]).astype("uint8")
        f15_picks[sd] = full

    # F12 GPU PanelMixNet (3 seeds)
    f12_meta = json.loads((F12_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
    f12_ckpts = torch.load(F12_OUT / f"fold{s}.pt", map_location="cpu", weights_only=False)
    f12_cfg = f12_meta["config"]
    g_raw_f12 = xv_mh
    if f12_cfg["use_rgb"]:
        assert rgb_s38_fn is not None, f"RGB extractor required for S{s} f12!"
        g_raw_f12 = np.column_stack((xv_mh, rgb_s38_fn(ix))).astype(np.float32)

    b_ev_f12 = build_beam_features(order[ix], gps_shift9[ix])
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    f12_picks = {}
    for sd in SEEDS:
        ckpt = f12_ckpts[sd]
        net = PanelMixNet(
            ctx_in=int(ckpt["ctx_in"]),
            beam_in=16,
            n_modes=16,
            use_codebook=bool(ckpt["use_codebook"]),
        ).to(device)
        net.load_state_dict(ckpt["state"])
        net.eval()
        g_ev = ((g_raw_f12 - ckpt["mean"]) / ckpt["std"]).astype(np.float32)
        pi_all, p_all, gh_all = [], [], []
        with torch.no_grad():
            for start in range(0, len(b_ev_f12), 512):
                xb = torch.from_numpy(b_ev_f12[start:start + 512]).to(device)
                xg = torch.from_numpy(g_ev[start:start + 512]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pi_l, z_m, gh = net(xb, xg)
                pi_all.append(F.softmax(pi_l.float(), dim=-1).cpu())
                p_all.append(torch.sigmoid(z_m.float()).cpu())
                gh_all.append(gh.float().cpu())
        pr_dict = dict(pi=torch.cat(pi_all, 0), P=torch.cat(p_all, 0), gap_hat=torch.cat(gh_all, 0))
        full = gps_shift9.copy()
        full[ix] = decode_panelmix_choices(
            pr_dict, gps_shift9[ix], f12_cfg["mode"], float(f12_cfg["beta"]), float(f12_cfg["margin"]), device
        )
        f12_picks[sd] = full

    return dict(
        ix=ix,
        order=order,
        f11_anchors=f11_anc,
        geometry_contiguous=geometry_picks,
        gps_shift9=gps_shift9,
        const_rescue_1=const_rescue_1,
        beyond64_primary=beyond64_primary,
        f11_synthesis_hgb_panel_slot=f11_picks,
        f12_gpu_neural_setcover=f12_picks,
        f14_power_aware_f11=f14_picks,
        f15_power_anchors_multihorizon=f15_picks,
    )


def verify_val_preflight(device: torch.device) -> None:
    """Mandatory pre-flight gate on val shards: must pass bit-identical checks before opening calib/test."""
    print("=== Stage 2: Pre-Flight Bit-Identity Gate on Validation ===", flush=True)
    rgb_cache = build_rgb_cache()

    for s in SCENARIOS:
        with np.load(c.DEST / f"val_{s}.npz") as f:
            g, t, rows, p = f["gps"], f["times"], f["rows"], f["profiles"]
        nseq = len(g) // 187
        assert len(g) % 187 == 0
        seq_ids = np.repeat(np.arange(nseq, dtype=np.int32), 187)

        rgb_fn = None
        if s == 38:
            def _rgb38(ix_sub):
                return _f05_extract_rgb_for_bundle(
                    rgb_cache, "val", np.full(len(ix_sub), 38, dtype=np.int32), ix_sub, "tempstill"
                )
            rgb_fn = _rgb38

        res = run_frozen_models_for_scenario(s, g, t, rows, seq_ids, rgb_s38_fn=rgb_fn, device=device)

        # Compare deterministic models strictly array_equal
        with np.load(tr.OUT / f"choices{s}.npz") as arch:
            np.testing.assert_array_equal(res["gps_shift9"], arch["shift_9"])
        with np.load(ROOT / f"results/controls_v1/choices{s}.npz") as arch:
            np.testing.assert_array_equal(res["const_rescue_1"], arch["const_rescue_1"])
        with np.load(b64.OUT / f"choices{s}.npz") as arch:
            np.testing.assert_array_equal(res["beyond64_primary"], arch["primary"])

        # Compare 3-seed tree models strictly array_equal
        for sd in SEEDS:
            with np.load(F11_OUT / f"choices{s}_seed{sd}.npz") as arch:
                np.testing.assert_array_equal(res["f11_synthesis_hgb_panel_slot"][sd], arch["primary"])
            with np.load(F14_OUT / f"choices{s}_seed{sd}.npz") as arch:
                np.testing.assert_array_equal(res["f14_power_aware_f11"][sd], arch["primary"])
            with np.load(F15_OUT / f"choices{s}_seed{sd}.npz") as arch:
                np.testing.assert_array_equal(res["f15_power_anchors_multihorizon"][sd], arch["primary"])

            # Compare F12 GPU model (allow minor bf16 GPU tie difference <= 0.1% rows & <= 0.02 pp / 0.01 dB)
            with np.load(F12_OUT / f"choices{s}_seed{sd}.npz") as arch:
                saved = arch["primary"]
                recomp = res["f12_gpu_neural_setcover"][sd]
                exact_match = float(np.all(recomp == saved, axis=1).mean())
                row_ix = np.arange(len(p))[:, None]
                g_sav = p.max(1) - p[row_ix, saved].max(1)
                g_rec = p.max(1) - p[row_ix, recomp].max(1)
                d_3db = abs(100.0 * float((g_rec <= 3.0).mean()) - 100.0 * float((g_sav <= 3.0).mean()))
                d_apl = abs(float(g_rec.mean(dtype="d")) - float(g_sav.mean(dtype="d")))
                assert exact_match >= 0.999 and d_3db <= 0.02 and d_apl <= 0.01, (
                    f"F12 S{s} seed {sd} parity failed: match={exact_match:.5f}, d3={d_3db:.4f}, dapl={d_apl:.5f}"
                )
        print(f"  S{s}: Exact bit-identity passed for GPS, const_rescue_1, beyond64, F11, F14, F15 (all seeds); F12 parity OK.", flush=True)


def export_locked_shards(device: torch.device) -> dict:
    """Export non-destructive calib & test shards from sealed publication_v1 receipt + raw data, plus S38 RGB parity check."""
    print("=== Stage 3: Exporting & Verifying Locked Calib/Test Shards ===", flush=True)
    LOCKED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((PUB_CACHE / "receipt.json").read_text(encoding="utf-8"))
    manifest_path = PUB_CACHE / "manifest.jsonl"
    arrays_path = PUB_CACHE / "arrays.npz"
    assert sha256_file(manifest_path) == receipt["manifest_sha256"], "publication_v1 manifest digest mismatch!"
    assert sha256_file(arrays_path) == receipt["arrays_sha256"], "publication_v1 arrays digest mismatch!"

    manifest = pd.read_json(manifest_path, lines=True)

    # Verify strict cross-split disjointness across train, val, calib, test
    for s in SCENARIOS:
        csv_path = ROOT / f"data/raw/scenario{s}/scenario{s}.csv"
        assert sha256_file(csv_path) == receipt["csv_sha256"][str(s)], f"CSV digest mismatch S{s}"
        seen_blocks, seen_seqs, seen_rows = set(), set(), set()
        for sp in ("train", "val", "calib", "test"):
            sub = manifest[(manifest.scenario == s) & (manifest.split == sp)]
            blks = set(sub.block_key)
            seqs = set(sub.seq_index)
            rids = set(sub.y_index)
            for xi in sub.x_indices:
                rids.update(xi)
            assert not (blks & seen_blocks), f"Block overlap S{s} {sp}"
            assert not (seqs & seen_seqs), f"Seq overlap S{s} {sp}"
            assert not (rids & seen_rows), f"Raw row overlap S{s} {sp}"
            seen_blocks |= blks
            seen_seqs |= seqs
            seen_rows |= rids

    with np.load(arrays_path) as arr_f:
        all_profiles = arr_f["profiles"]

    shard_hashes = {}
    csv_cache = {}
    for s in SCENARIOS:
        csv_cache[s] = pd.read_csv(ROOT / f"data/raw/scenario{s}/scenario{s}.csv")

    for sp in ("calib", "test"):
        for s in SCENARIOS:
            out_path = LOCKED_DATA_DIR / f"{sp}_{s}.npz"
            sha_path = out_path.with_suffix(".sha256")
            if out_path.exists() and sha_path.exists():
                assert sha256_file(out_path) == sha_path.read_text(encoding="utf-8").strip()
                shard_hashes[f"{sp}_{s}"] = sha_path.read_text(encoding="utf-8").strip()
                continue
            df = csv_cache[s]
            folder = ROOT / f"data/raw/scenario{s}"
            sub = manifest[(manifest.scenario == s) & (manifest.split == sp)].sort_values("global_index")
            x_row_idx = np.stack(sub.x_indices.to_numpy()).astype(np.int64)
            y_row_idx = sub.y_index.to_numpy().astype(np.int64)
            gi = sub.global_index.to_numpy().astype(np.int64)
            target_beam = sub.target_beam.to_numpy().astype(np.int64)

            coords_all = df[[f"unit{u}_gps1_{k}" for u in (1, 2) for k in ("lat", "lon", "hdop")]].to_numpy()
            times_all = pd.to_timedelta(df.timestamp.str.replace("-", ":", regex=False)).dt.total_seconds().to_numpy()
            abs_all = df.abs_index.to_numpy()

            gps = coords_all[x_row_idx].astype(np.float64)
            times = times_all[x_row_idx].astype(np.float64)
            rows = abs_all[x_row_idx].astype(np.int64)
            targets = abs_all[y_row_idx].astype(np.int64)
            seq_ids = sub.seq_index.to_numpy().astype(np.int32)
            blocks = sub.block_key.str.split(":").str[1].astype(np.int64).to_numpy()
            profiles = all_profiles[gi].astype(np.float32)

            assert np.isfinite(gps).all() and np.isfinite(times).all() and np.isfinite(profiles).all()
            np.testing.assert_array_equal(profiles.argmax(1), target_beam)
            # Spot check 3 rows directly from raw unit1/pwr{1..4}
            for idx_spot in (0, len(sub) // 2, len(sub) - 1):
                p_files = [df[f"unit1_pwr{k}"].iloc[y_row_idx[idx_spot]] for k in range(1, 5)]
                np.testing.assert_allclose(read_power((folder, p_files)), profiles[idx_spot], atol=1e-4)

            tmp = out_path.with_suffix(".tmp.npz")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    gps=gps,
                    times=times,
                    rows=rows,
                    targets=targets,
                    x_row_idx=x_row_idx,
                    seq_index=seq_ids,
                    blocks=blocks,
                    profiles=profiles,
                )
            tmp.replace(out_path)
            h = sha256_file(out_path)
            atomic_write_text(sha_path, h)
            shard_hashes[f"{sp}_{s}"] = h
            print(f"  Exported {sp}_{s}.npz (n={len(sub)}, sha256={h[:12]}...)", flush=True)

    # Extract frozen EfficientNet-B3 spatial features for S38 calib+test (only needed frames + parity check on 24 val frames)
    rgb_locked_path = LOCKED_DATA_DIR / "s38_rgb_locked.npz"
    rgb_locked_sha = rgb_locked_path.with_suffix(".sha256")
    if not (rgb_locked_path.exists() and rgb_locked_sha.exists() and sha256_file(rgb_locked_path) == rgb_locked_sha.read_text(encoding="utf-8").strip()):
        df38 = csv_cache[38]
        folder38 = ROOT / "data/raw/scenario38"
        sub_val38 = manifest[(manifest.scenario == 38) & (manifest.split == "val")].sort_values("global_index")
        val38_x0 = np.stack(sub_val38.x_indices.to_numpy())[:, 0]

        sub_need38 = manifest[(manifest.scenario == 38) & (manifest.split.isin(["calib", "test"]))].sort_values("global_index")
        need_frames = set()
        for _, g_sq in sub_need38.groupby("seq_index", sort=False):
            gx = np.stack(g_sq.x_indices.to_numpy())
            need_frames.update(gx.ravel().tolist())
            if len(gx) > 8:
                ids9 = gx[8:, :1] + np.arange(-8, 9, 2)
                assert ids9.min() >= gx[0, 0]
                need_frames.update(ids9.ravel().tolist())
        frame_ids = np.array(sorted(need_frames), dtype=np.int64)

        encoder = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1).features[:7].to(device).eval()
        mean_t = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        std_t = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

        def _decode_s38(i):
            views = []
            for col in ("unit1_rgb5", "unit1_rgb6"):
                with Image.open(folder38 / df38.at[int(i), col]) as im:
                    views.append(np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))
            return views

        def _extract_batch(idxs):
            with ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
                out_feats = np.empty((len(idxs), 8, 280), dtype=np.float16)
                for start in range(0, len(idxs), 24):
                    batch_ids = idxs[start:start + 24]
                    imgs = np.asarray(list(pool.map(_decode_s38, batch_ids))).reshape(-1, 224, 224, 3)
                    x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float() / 255.0
                    x = (x - mean_t) / std_t
                    maps = []
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        for layer, block in enumerate(encoder):
                            x = block(x)
                            if layer in (3, 6):
                                maps.append(adaptive_avg_pool2d(x, (2, 2)).flatten(2).transpose(1, 2))
                    vals = torch.cat(maps, dim=-1).reshape(len(batch_ids), 8, 280).half()
                    assert torch.isfinite(vals).all()
                    out_feats[start:start + len(batch_ids)] = vals.cpu().numpy()
                return out_feats

        # Parity check on 24 S38 val frames against swin_comparison_v1/s38.npy
        spot_ids = val38_x0[:24]
        spot_vals = _extract_batch(spot_ids)
        swin38 = np.load(ROOT / "data/processed/swin_comparison_v1/s38.npy", mmap_mode="r")
        np.testing.assert_allclose(spot_vals.astype(np.float32), swin38[spot_ids].astype(np.float32), atol=2e-2)
        print("  S38 EfficientNet-B3 spatial feature spot-check matched swin_comparison_v1/s38.npy (atol<=2e-2).", flush=True)

        locked_feats = _extract_batch(frame_ids)
        tmp_rgb = rgb_locked_path.with_suffix(".tmp.npz")
        with tmp_rgb.open("wb") as f:
            np.savez(f, frame_ids=frame_ids, features=locked_feats)
        tmp_rgb.replace(rgb_locked_path)
        atomic_write_text(rgb_locked_sha, sha256_file(rgb_locked_path))
        print(f"  Exported S38 locked visual cache ({len(frame_ids)} frames).", flush=True)

    shard_hashes["s38_rgb_locked"] = sha256_file(rgb_locked_path)
    return shard_hashes


def _oracle_picks_173(p: np.ndarray, order: np.ndarray, gps_base: np.ndarray, ix: np.ndarray, anchors: list[int]) -> np.ndarray:
    """Diagnostic non-deployable hindsight best of {gps_base} U f11_173_actions."""
    full = gps_base.copy()
    opts = f11_build_action_sets(order[ix], gps_base[ix], anchors)  # (N_ix, 173, 5)
    p_ix = p[ix]
    row = np.arange(len(ix))
    gap_base = p_ix.max(1) - p_ix[row[:, None], gps_base[ix]].max(1)
    gap_opts = p_ix.max(1, keepdims=True) - p_ix[row[:, None, None], opts.astype(np.int64)].max(2)
    best_act = gap_opts.argmin(1)
    best_opt_gap = gap_opts[row, best_act]
    use_opt = best_opt_gap < gap_base
    chosen = opts[row, best_act]
    full[ix] = np.where(use_opt[:, None], chosen, gps_base[ix]).astype("uint8")
    return full


def evaluate_split_unified(split: str, bundle: dict, model_outputs: dict) -> dict:
    """Compute unified multi-seed metrics + paired block bootstrap CIs across all methods."""
    methods = METHODS_ORDER

    def _collect_one(method_name: str):
        raw = model_outputs[method_name]
        is_multiseed = isinstance(next(iter(raw.values())), dict)
        s_maps = {sd: {s: raw[s][sd] for s in SCENARIOS} for sd in SEEDS} if is_multiseed else {218: raw}

        seed_rows = []
        scen_all = []
        boot_3db, boot_1db, boot_apl = [], [], []

        for sd, sm in s_maps.items():
            rng = np.random.default_rng(218)
            s_3_draws, s_1_draws, s_apl_draws = [], [], []
            scen_rows = []
            for s in SCENARIOS:
                vc = bundle[s]
                p, b, order, gps_base = vc["p"], vc["blocks"], vc["order"], vc["gps_base"]
                ids = sm[s]
                assert ids.shape == (len(p), 5)
                assert (np.diff(np.sort(ids.astype(int), axis=1), axis=1) > 0).all()
                outside = (~(ids[:, :, None] == order[:, None, :]).any(2)).sum(1)
                # Verify warmup invariant on all non-geometry deployable models
                if method_name != "geometry_contiguous":
                    pos = compute_pos_in_seq(vc["seq_index"])
                    np.testing.assert_array_equal(ids[pos < 8], gps_base[pos < 8])

                pmax = p.max(1)
                argmax = p.argmax(1)
                r_ix = np.arange(len(p))[:, None]
                gap = pmax - p[r_ix, ids].max(1)
                hit1 = gap <= 1.0
                hit3 = gap <= 3.0
                sev = gap > 10.0
                top1 = ids[:, 0] == argmax
                top5 = np.any(ids == argmax[:, None], axis=1)

                gap_gps = pmax - p[r_ix, gps_base].max(1)
                ref_hit = gap_gps <= 3.0
                excluded = (pmax - np.take_along_axis(p, order, 1).max(1)) > 3.0
                fb = np.all(ids == gps_base, axis=1)

                scen_rows.append(dict(
                    split=split, method=method_name, seed=sd, scenario=s,
                    n_windows=len(p),
                    top1=100.0 * float(top1.mean()),
                    top5_exact=100.0 * float(top5.mean()),
                    hit_1db=100.0 * float(hit1.mean()),
                    hit_3db=100.0 * float(hit3.mean()),
                    apl_db=float(gap.mean(dtype="d")),
                    sev_10db=100.0 * float(sev.mean()),
                    fallback_pct=100.0 * float(fb.mean()),
                    one=int((outside == 1).sum()),
                    two=int((outside == 2).sum()),
                    excluded=int(excluded.sum()),
                    rescued=int((excluded & hit3).sum()),
                    gains=int((hit3 & (~ref_hit)).sum()),
                    losses=int(((~hit3) & ref_hit).sum()),
                ))
                blocks, n_blk = np.unique(b, return_counts=True)
                draws = rng.integers(len(n_blk), size=(4000, len(n_blk)))
                c3 = np.array([int(hit3[b == blk].sum()) for blk in blocks])
                c1 = np.array([int(hit1[b == blk].sum()) for blk in blocks])
                sg = np.array([float(gap[b == blk].sum(dtype="d")) for blk in blocks])
                den = n_blk[draws].sum(1)
                s_3_draws.append(100.0 * c3[draws].sum(1) / den)
                s_1_draws.append(100.0 * c1[draws].sum(1) / den)
                s_apl_draws.append(sg[draws].sum(1) / den)

            df_s = pd.DataFrame(scen_rows).set_index("scenario")
            scen_all.extend(scen_rows)
            seed_rows.append(dict(
                split=split, method=method_name, seed=sd,
                top1=float(df_s["top1"].mean()),
                top5_exact=float(df_s["top5_exact"].mean()),
                hit_1db=float(df_s["hit_1db"].mean()),
                hit_3db=float(df_s["hit_3db"].mean()),
                apl_db=float(df_s["apl_db"].mean()),
                sev_10db=float(df_s["sev_10db"].mean()),
                s36=float(df_s.loc[36, "hit_3db"]),
                s37=float(df_s.loc[37, "hit_3db"]),
                s38=float(df_s.loc[38, "hit_3db"]),
                s39=float(df_s.loc[39, "hit_3db"]),
                apl36=float(df_s.loc[36, "apl_db"]),
                apl37=float(df_s.loc[37, "apl_db"]),
                apl38=float(df_s.loc[38, "apl_db"]),
                apl39=float(df_s.loc[39, "apl_db"]),
                omit36_3db=float(df_s.drop(36)["hit_3db"].mean()),
                omit37_3db=float(df_s.drop(37)["hit_3db"].mean()),
                omit38_3db=float(df_s.drop(38)["hit_3db"].mean()),
                omit39_3db=float(df_s.drop(39)["hit_3db"].mean()),
                omit36_apl=float(df_s.drop(36)["apl_db"].mean()),
                omit37_apl=float(df_s.drop(37)["apl_db"].mean()),
                omit38_apl=float(df_s.drop(38)["apl_db"].mean()),
                omit39_apl=float(df_s.drop(39)["apl_db"].mean()),
                fallback_pct=float(df_s["fallback_pct"].mean()),
                one=int(df_s["one"].sum()),
                two=int(df_s["two"].sum()),
                excluded=int(df_s["excluded"].sum()),
                rescued=int(df_s["rescued"].sum()),
                gains=int(df_s["gains"].sum()),
                losses=int(df_s["losses"].sum()),
            ))
            boot_3db.append(np.mean(s_3_draws, axis=0))
            boot_1db.append(np.mean(s_1_draws, axis=0))
            boot_apl.append(np.mean(s_apl_draws, axis=0))

        df_sd = pd.DataFrame(seed_rows)
        agg = dict(
            split=split,
            method=method_name,
            n_seeds=len(s_maps),
            top1=float(df_sd["top1"].mean()),
            top5_exact=float(df_sd["top5_exact"].mean()),
            hit_1db=float(df_sd["hit_1db"].mean()),
            hit_3db=float(df_sd["hit_3db"].mean()),
            hit_3db_std=float(df_sd["hit_3db"].std(ddof=0)),
            apl_db=float(df_sd["apl_db"].mean()),
            apl_std=float(df_sd["apl_db"].std(ddof=0)),
            sev_10db=float(df_sd["sev_10db"].mean()),
            s36=float(df_sd["s36"].mean()),
            s37=float(df_sd["s37"].mean()),
            s38=float(df_sd["s38"].mean()),
            s39=float(df_sd["s39"].mean()),
            apl36=float(df_sd["apl36"].mean()),
            apl37=float(df_sd["apl37"].mean()),
            apl38=float(df_sd["apl38"].mean()),
            apl39=float(df_sd["apl39"].mean()),
            omit36_3db=float(df_sd["omit36_3db"].mean()),
            omit37_3db=float(df_sd["omit37_3db"].mean()),
            omit38_3db=float(df_sd["omit38_3db"].mean()),
            omit39_3db=float(df_sd["omit39_3db"].mean()),
            omit36_apl=float(df_sd["omit36_apl"].mean()),
            omit37_apl=float(df_sd["omit37_apl"].mean()),
            omit38_apl=float(df_sd["omit38_apl"].mean()),
            omit39_apl=float(df_sd["omit39_apl"].mean()),
            fallback_pct=float(df_sd["fallback_pct"].mean()),
            one=float(df_sd["one"].mean()),
            two=float(df_sd["two"].mean()),
            excluded=float(df_sd["excluded"].mean()),
            rescued=float(df_sd["rescued"].mean()),
            gains=float(df_sd["gains"].mean()),
            losses=float(df_sd["losses"].mean()),
        )

        # Block breakdown using seed 218 (first seed) or deterministic picks
        blk_rows = []
        s_map0 = s_maps[218]
        for s in SCENARIOS:
            vc = bundle[s]
            p, b, gps_base = vc["p"], vc["blocks"], vc["gps_base"]
            ids = s_map0[s]
            gap = p.max(1) - p[np.arange(len(p))[:, None], ids].max(1)
            hit3 = gap <= 3.0
            hit1 = gap <= 1.0
            for blk in np.unique(b):
                m = b == blk
                blk_rows.append(dict(
                    split=split, method=method_name, scenario=s, block=int(blk),
                    n=int(m.sum()),
                    hit_3db=100.0 * float(hit3[m].mean()),
                    hit_1db=100.0 * float(hit1[m].mean()),
                    apl_db=float(gap[m].mean(dtype="d")),
                ))

        return (
            agg,
            df_sd,
            pd.DataFrame(scen_rows if False else scen_all),
            pd.DataFrame(blk_rows),
            np.mean(boot_3db, axis=0),
            np.mean(boot_1db, axis=0),
            np.mean(boot_apl, axis=0),
        )

    collected = {m: _collect_one(m) for m in methods}
    gps_agg, _, _, _, gps_b3, gps_b1, gps_bapl = collected["gps_shift9"]
    ctrl_agg, _, _, _, ctrl_b3, ctrl_b1, ctrl_bapl = collected["const_rescue_1"]
    f11_agg, _, _, _, f11_b3, f11_b1, f11_bapl = collected["f11_synthesis_hgb_panel_slot"]

    summary_rows = []
    for m in methods:
        agg, _, _, _, b3, b1, bapl = collected[m]
        for tag, ref_agg, rb3, rb1, rbapl in [
            ("gps", gps_agg, gps_b3, gps_b1, gps_bapl),
            ("ctrl", ctrl_agg, ctrl_b3, ctrl_b1, ctrl_bapl),
            ("f11", f11_agg, f11_b3, f11_b1, f11_bapl),
        ]:
            d3_lo, d3_hi = np.percentile(b3 - rb3, [2.5, 97.5])
            da_lo, da_hi = np.percentile(bapl - rbapl, [2.5, 97.5])
            agg[f"d3_vs_{tag}"] = agg["hit_3db"] - ref_agg["hit_3db"]
            agg[f"d3_vs_{tag}_lo"] = float(d3_lo)
            agg[f"d3_vs_{tag}_hi"] = float(d3_hi)
            agg[f"dapl_vs_{tag}"] = agg["apl_db"] - ref_agg["apl_db"]
            agg[f"dapl_vs_{tag}_lo"] = float(da_lo)
            agg[f"dapl_vs_{tag}_hi"] = float(da_hi)
            if tag == "f11":
                d1_lo, d1_hi = np.percentile(b1 - rb1, [2.5, 97.5])
                agg["d1_vs_f11"] = agg["hit_1db"] - ref_agg["hit_1db"]
                agg["d1_vs_f11_lo"] = float(d1_lo)
                agg["d1_vs_f11_hi"] = float(d1_hi)

        agg["loso_gps_3db_min"] = min(agg[f"omit{s}_3db"] - gps_agg[f"omit{s}_3db"] for s in SCENARIOS)
        agg["loso_ctrl_3db_min"] = min(agg[f"omit{s}_3db"] - ctrl_agg[f"omit{s}_3db"] for s in SCENARIOS)
        agg["loso_gps_apl_max"] = max(agg[f"omit{s}_apl"] - gps_agg[f"omit{s}_apl"] for s in SCENARIOS)
        agg["loso_ctrl_apl_max"] = max(agg[f"omit{s}_apl"] - ctrl_agg[f"omit{s}_apl"] for s in SCENARIOS)
        summary_rows.append(agg)

    return dict(
        summary=pd.DataFrame(summary_rows),
        seeds=pd.concat([collected[m][1] for m in methods], ignore_index=True),
        scenarios=pd.concat([collected[m][2] for m in methods], ignore_index=True),
        blocks=pd.concat([collected[m][3] for m in methods], ignore_index=True),
    )


def build_val_unified_bundle_and_outputs() -> tuple[dict, dict]:
    """Assemble archived val picks cleanly into the unified format without touching calib/test."""
    bundle = {}
    outputs = {m: {} for m in METHODS_ORDER}
    for m in ("f11_synthesis_hgb_panel_slot", "f12_gpu_neural_setcover", "f14_power_aware_f11", "f15_power_anchors_multihorizon"):
        outputs[m] = {s: {} for s in SCENARIOS}

    for s in SCENARIOS:
        with np.load(c.DEST / f"val_{s}.npz") as f:
            g, t, rows, p, b = f["gps"], f["times"], f["rows"], f["profiles"], f["blocks"]
        assert len(g) % 187 == 0
        seq_ids = np.repeat(np.arange(len(g) // 187, dtype=np.int32), 187)
        ca_meta = json.loads((tr.PRIOR / f"fold{s}.json").read_text(encoding="utf-8"))
        _, _, _, _, _, order = compute_base_gps_inputs(g, t, int(ca_meta["offset"]), ca_meta["base"])
        with np.load(tr.OUT / f"choices{s}.npz") as arch:
            gps_base = arch["shift_9"].astype("uint8")
        ix, _, _ = histories_by_seq(g, t, rows, seq_ids, 9)
        f11_anc = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))["anchors"]

        bundle[s] = dict(p=p, blocks=b, order=order, gps_base=gps_base, seq_index=seq_ids)
        outputs["geometry_contiguous"][s] = order[:, :5].astype("uint8")
        outputs["gps_shift9"][s] = gps_base
        outputs["const_rescue_1"][s] = np.load(ROOT / f"results/controls_v1/choices{s}.npz")["const_rescue_1"].astype("uint8")
        outputs["beyond64_primary"][s] = np.load(b64.OUT / f"choices{s}.npz")["primary"].astype("uint8")
        for sd in SEEDS:
            outputs["f11_synthesis_hgb_panel_slot"][s][sd] = np.load(F11_OUT / f"choices{s}_seed{sd}.npz")["primary"].astype("uint8")
            outputs["f12_gpu_neural_setcover"][s][sd] = np.load(F12_OUT / f"choices{s}_seed{sd}.npz")["primary"].astype("uint8")
            outputs["f14_power_aware_f11"][s][sd] = np.load(F14_OUT / f"choices{s}_seed{sd}.npz")["primary"].astype("uint8")
            outputs["f15_power_anchors_multihorizon"][s][sd] = np.load(F15_OUT / f"choices{s}_seed{sd}.npz")["primary"].astype("uint8")
        outputs["oracle_173action_ceiling_diag"][s] = _oracle_picks_173(p, order, gps_base, ix, f11_anc)

    return bundle, outputs


def run_locked_split(split: str, s38_feat_map: dict, device: torch.device) -> tuple[dict, pd.DataFrame, dict]:
    """Run one-shot inference and evaluation on a locked split (calib or test)."""
    print(f"=== Stage 4 ({split}): One-Shot Inference & Scoring ===", flush=True)
    bundle = {}
    outputs = {m: {} for m in METHODS_ORDER}
    for m in ("f11_synthesis_hgb_panel_slot", "f12_gpu_neural_setcover", "f14_power_aware_f11", "f15_power_anchors_multihorizon"):
        outputs[m] = {s: {} for s in SCENARIOS}

    for s in SCENARIOS:
        with np.load(LOCKED_DATA_DIR / f"{split}_{s}.npz") as f:
            g, t, rows, p = f["gps"], f["times"], f["rows"], f["profiles"]
            b, seq_ids, x_row_idx = f["blocks"], f["seq_index"], f["x_row_idx"]

        rgb_fn = None
        if s == 38:
            def _rgb38(ix_sub, xr=x_row_idx):
                return extract_s38_visual_descriptors_from_map(s38_feat_map, xr, ix_sub)
            rgb_fn = _rgb38

        res = run_frozen_models_for_scenario(s, g, t, rows, seq_ids, rgb_s38_fn=rgb_fn, device=device)
        ix = res["ix"]
        order = res["order"]
        gps_base = res["gps_shift9"]

        bundle[s] = dict(p=p, blocks=b, order=order, gps_base=gps_base, seq_index=seq_ids)
        outputs["geometry_contiguous"][s] = res["geometry_contiguous"]
        outputs["gps_shift9"][s] = gps_base
        outputs["const_rescue_1"][s] = res["const_rescue_1"]
        outputs["beyond64_primary"][s] = res["beyond64_primary"]
        for m in ("f11_synthesis_hgb_panel_slot", "f12_gpu_neural_setcover", "f14_power_aware_f11", "f15_power_anchors_multihorizon"):
            outputs[m][s] = res[m]
        outputs["oracle_173action_ceiling_diag"][s] = _oracle_picks_173(p, order, gps_base, ix, res["f11_anchors"])

        # Save local replayable choice arrays
        save_dict = {
            "geometry_contiguous": outputs["geometry_contiguous"][s],
            "gps_shift9": outputs["gps_shift9"][s],
            "const_rescue_1": outputs["const_rescue_1"][s],
            "beyond64_primary": outputs["beyond64_primary"][s],
            "oracle_173action_ceiling_diag": outputs["oracle_173action_ceiling_diag"][s],
        }
        for m in ("f11_synthesis_hgb_panel_slot", "f12_gpu_neural_setcover", "f14_power_aware_f11", "f15_power_anchors_multihorizon"):
            for sd in SEEDS:
                save_dict[f"{m}_seed{sd}"] = outputs[m][s][sd]
        ch_path = OUT_DIR / f"choices_{split}_{s}.npz"
        tmp_ch = ch_path.with_suffix(".tmp.npz")
        with tmp_ch.open("wb") as f_ch:
            np.savez(f_ch, **save_dict)
        tmp_ch.replace(ch_path)

    ev = evaluate_split_unified(split, bundle, outputs)
    for k in ("summary", "seeds", "scenarios", "blocks"):
        ev[k].to_csv(OUT_DIR / f"{split}_{k}.csv", index=False)
    return ev, ev["summary"], {s: sha256_file(OUT_DIR / f"choices_{split}_{s}.npz") for s in SCENARIOS}


def write_locked_report(combined_df: pd.DataFrame) -> None:
    lines = [
        "# Locked One-Shot Confirmatory Evaluation Report (Calib & Test)",
        "",
        f"Generated: {datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}  ",
        "Protocol: [LOCKED_EVAL_PROTOCOL_V1.md](../../paper/LOCKED_EVAL_PROTOCOL_V1.md)  ",
        "Machine-readable summary: [combined_val_calib_test.csv](combined_val_calib_test.csv)",
        "",
        "## 1. Main Ladder Across Val, Held-Out Calib, and Locked Test",
        "",
        "| Split | Method | Top-1 | Top-5 Exact | Within-1 dB | Within-3 dB | APL (dB) | Sev >10 dB | Δ3dB vs GPS | ΔAPL vs GPS [95% CI] | Omit-39 APL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for sp in ("val", "calib", "test"):
        sub = combined_df[combined_df["split"] == sp]
        for _, r in sub.iterrows():
            ci = f"{r['dapl_vs_gps']:+.3f} [{r['dapl_vs_gps_lo']:+.3f}, {r['dapl_vs_gps_hi']:+.3f}]" if r["method"] != "gps_shift9" else "0.000"
            lines.append(
                f"| {sp} | `{r['method']}` | {r['top1']:.2f}% | {r['top5_exact']:.2f}% | {r['hit_1db']:.2f}% | "
                f"{r['hit_3db']:.2f}% | {r['apl_db']:.4f} | {r['sev_10db']:.2f}% | {r['d3_vs_gps']:+.2f} pp | {ci} | {r['omit39_apl']:.4f} |"
            )

    lines.extend(["", "## 2. Key Confirmatory Checks (`f14_power_aware_f11` vs Controls on Locked Test)", ""])
    ts = combined_df[combined_df["split"] == "test"].set_index("method")
    f14 = ts.loc["f14_power_aware_f11"]
    f11 = ts.loc["f11_synthesis_hgb_panel_slot"]
    f12 = ts.loc["f12_gpu_neural_setcover"]
    f15 = ts.loc["f15_power_anchors_multihorizon"]
    ctrl = ts.loc["const_rescue_1"]
    gps = ts.loc["gps_shift9"]

    lines.extend([
        f"- **Champion `f14` vs `gps_shift9`:** Within-3 dB = `{f14['hit_3db']:.2f}%` vs `{gps['hit_3db']:.2f}%` (`{f14['d3_vs_gps']:+.2f} pp`, 95% CI `[{f14['d3_vs_gps_lo']:+.2f}, {f14['d3_vs_gps_hi']:+.2f}]`); APL = `{f14['apl_db']:.4f} dB` vs `{gps['apl_db']:.4f} dB` (`{f14['dapl_vs_gps']:+.4f} dB`, 95% CI `[{f14['dapl_vs_gps_lo']:+.4f}, {f14['dapl_vs_gps_hi']:+.4f}]`).",
        f"- **Champion `f14` vs `const_rescue_1`:** Within-3 dB `{f14['d3_vs_ctrl']:+.2f} pp` (CI `[{f14['d3_vs_ctrl_lo']:+.2f}, {f14['d3_vs_ctrl_hi']:+.2f}]`), APL `{f14['dapl_vs_ctrl']:+.4f} dB` (CI `[{f14['dapl_vs_ctrl_lo']:+.4f}, {f14['dapl_vs_ctrl_hi']:+.4f}]`). Notice `omit39_apl`: `f14={f14['omit39_apl']:.4f} dB` vs `ctrl={ctrl['omit39_apl']:.4f} dB` vs `gps={gps['omit39_apl']:.4f} dB`.",
        f"- **LOSO Minimum across all 4 leave-one-scenario-out folds on `test`:** `loso_gps_3db_min={f14['loso_gps_3db_min']:+.2f} pp`, `loso_ctrl_3db_min={f14['loso_ctrl_3db_min']:+.2f} pp`, `loso_gps_apl_max={f14['loso_gps_apl_max']:+.4f} dB`, `loso_ctrl_apl_max={f14['loso_ctrl_apl_max']:+.4f} dB`.",
        f"- **Power-Aware Ablation (`f14` vs `f11`):** Within-1 dB `{f14['d1_vs_f11']:+.2f} pp` (CI `[{f14['d1_vs_f11_lo']:+.2f}, {f14['d1_vs_f11_hi']:+.2f}]`), APL `{f14['dapl_vs_f11']:+.4f} dB` (CI `[{f14['dapl_vs_f11_lo']:+.4f}, {f14['dapl_vs_f11_hi']:+.4f}]`).",
        f"- **Exact-Accuracy vs Power-Loss Paradox (`f12` vs `f14`):** On unseen `test`, GPU `PanelMixNet` (`f12`) achieves Top-5 exact `{f12['top5_exact']:.2f}%` vs `{f14['top5_exact']:.2f}%`, yet scores only `{f12['hit_3db']:.2f}%` Within-3 dB and `{f12['apl_db']:.4f} dB` APL vs `f14`'s `{f14['hit_3db']:.2f}%` and `{f14['apl_db']:.4f} dB`.",
        f"- **Pre-Registered Secondary Variant (`f15`):** `{f15['hit_3db']:.2f}%` Within-3 dB, `{f15['hit_1db']:.2f}%` Within-1 dB, `{f15['apl_db']:.4f} dB` APL on locked `test`.",
    ])
    atomic_write_text(OUT_DIR / "LOCKED_EVAL_REPORT.md", "\n".join(lines) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_locked_eval_v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Locked Eval V1 running on device={device}", flush=True)

    ckpt_hashes = verify_frozen_checkpoints()
    verify_val_preflight(device)
    shard_hashes = export_locked_shards(device)

    with np.load(LOCKED_DATA_DIR / "s38_rgb_locked.npz") as f_rgb:
        f_ids = f_rgb["frame_ids"]
        f_vals = f_rgb["features"]
        s38_feat_map = {int(fid): f_vals[i] for i, fid in enumerate(f_ids)}

    val_bundle, val_outputs = build_val_unified_bundle_and_outputs()
    val_ev = evaluate_split_unified("val", val_bundle, val_outputs)
    for k in ("summary", "seeds", "scenarios", "blocks"):
        val_ev[k].to_csv(OUT_DIR / f"val_{k}.csv", index=False)

    _, calib_sum, calib_ch_hashes = run_locked_split("calib", s38_feat_map, device)
    _, test_sum, test_ch_hashes = run_locked_split("test", s38_feat_map, device)

    combined = pd.concat([val_ev["summary"], calib_sum, test_sum], ignore_index=True)
    combined.to_csv(OUT_DIR / "combined_val_calib_test.csv", index=False)
    write_locked_report(combined)

    freeze_record = dict(
        generated_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        protocol_sha256=sha256_file(PROTOCOL_PATH),
        script_sha256=sha256_file(Path(__file__).resolve()),
        checkpoints=ckpt_hashes,
        shards=shard_hashes,
        choices_hashes=dict(calib=calib_ch_hashes, test=test_ch_hashes),
        output_csv_sha256={
            name: sha256_file(OUT_DIR / name)
            for name in (
                "val_summary.csv", "calib_summary.csv", "test_summary.csv",
                "combined_val_calib_test.csv", "calib_blocks.csv", "test_blocks.csv",
                "calib_scenarios.csv", "test_scenarios.csv",
            )
        },
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    atomic_write_text(OUT_DIR / "freeze.json", json.dumps(freeze_record, indent=2) + "\n")
    update_status(active_job="locked_eval_v1_complete", locked_eval_elapsed_sec=freeze_record["elapsed_sec"])

    print("\n=== LOCKED TEST SUMMARY ===", flush=True)
    cols = ["method", "top5_exact", "hit_1db", "hit_3db", "apl_db", "sev_10db", "omit39_apl"]
    print(test_sum[cols].round(4).to_string(index=False))
    print(f"\nCompleted in {freeze_record['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
