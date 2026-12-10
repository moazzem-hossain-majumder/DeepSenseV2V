"""Family 12 (GPU Deep Neural Set-Cover): PanelMixNet predicting M=16 latent beam modes + exact submodular 5-beam optimization."""
import json
from itertools import combinations
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from src.beyond64 import c, features as features_b64
from src.study_v2_common import (
    ROOT,
    SEEDS,
    atomic_joblib_dump,
    atomic_write_text,
    build_crossfit_cache,
    evaluate_multiseed_picks,
    load_primary_ref_picks,
    load_val_bundle,
    passes_operational_rule,
    study_sources,
    update_status,
)
from src.study_v2_families import (
    build_rgb_cache,
    causal_multihorizon_features,
    _f05_extract_rgb_for_bundle,
    scenario_weights,
    score_inner_predictions,
    select_representative,
)

OUT = ROOT / "results/study_v3/f12_gpu_neural_setcover"
PROTOCOL_V3 = ROOT / "paper/STUDY_V3_GPU_SYNTHESIS.md"

CONFIGS = [
    ("equiv_mix16_swap", "equiv", "swap", 0.05, 0.0, False),
    ("equiv_mix16_cons", "equiv", "cons", 0.05, 0.015, False),
    ("dual_mix16_swap", "dual", "swap", 0.05, 0.0, False),
    ("dual_mix16_cons", "dual", "cons", 0.05, 0.015, False),
    ("dual_mix16_deficit", "dual", "swap", 0.15, 0.0, False),
    ("dual_mix16_rgb", "dual_rgb", "swap", 0.05, 0.0, True),
]


def build_beam_features(order: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Build (N, 256, 16) causal beam-geometry and panel-indexed tensor."""
    n = len(order)
    c0 = order[:, :1].astype(np.int32)
    p_c = c0 // 64
    pos_c = c0 % 64

    bm = np.arange(256, dtype=np.int32)[None, :]
    p_b = bm // 64
    pos_b = bm % 64

    delta = ((bm - c0 + 128) % 256) - 128
    ang = (2.0 * np.pi / 256.0) * delta

    k035 = np.exp(-0.5 * (ang / 0.35) ** 2)
    k080 = np.exp(-0.5 * (ang / 0.80) ** 2)
    d_norm = delta / 128.0
    s_ang = np.sin(ang)
    c_ang = np.cos(ang)

    rel_p = (p_b - p_c) % 4
    oh0 = (rel_p == 0).astype(np.float32)
    oh1 = (rel_p == 1).astype(np.float32)
    oh2 = (rel_p == 2).astype(np.float32)
    oh3 = (rel_p == 3).astype(np.float32)

    pos_norm = np.broadcast_to(pos_b / 63.0, (n, 256))
    mid_dist = np.broadcast_to(np.abs(pos_b - 31.5) / 31.5, (n, 256))
    align_cos = np.cos(np.pi * (pos_b - pos_c) / 64.0)
    mirror_cos = np.cos(np.pi * (pos_b - (63 - pos_c)) / 64.0)

    in_base = np.zeros((n, 256), dtype=np.float32)
    np.put_along_axis(in_base, base.astype(np.int64), 1.0, axis=1)

    in_k64 = np.zeros((n, 256), dtype=np.float32)
    k64_rank = np.zeros((n, 256), dtype=np.float32)
    ranks = np.broadcast_to(((64.0 - np.arange(64, dtype=np.float32)) / 64.0)[None, :], (n, 64))
    np.put_along_axis(in_k64, order.astype(np.int64), 1.0, axis=1)
    np.put_along_axis(k64_rank, order.astype(np.int64), ranks, axis=1)

    feats = np.stack([
        k035, k080, d_norm, s_ang, c_ang,
        oh0, oh1, oh2, oh3,
        pos_norm, mid_dist, align_cos, mirror_cos,
        in_base, in_k64, k64_rank,
    ], axis=-1).astype(np.float32)
    return feats


class PanelConvBlock(nn.Module):
    def __init__(self, ch: int = 64, ctx_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=5, padding=2)
        self.norm2 = nn.GroupNorm(8, ch)
        self.film = nn.Linear(ctx_dim, 2 * ch)

    def forward(self, x, ctx_4p):
        # x: (B*4, C, 64), ctx_4p: (B*4, ctx_dim)
        h = F.gelu(self.norm1(self.conv1(x)))
        gamma, beta = self.film(ctx_4p).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = F.gelu(self.norm2(self.conv2(h)))
        return x + h


class PanelMixNet(nn.Module):
    def __init__(self, ctx_in: int = 33, beam_in: int = 16, n_modes: int = 16, use_codebook: bool = True):
        super().__init__()
        self.n_modes = n_modes
        self.use_codebook = use_codebook

        self.ctx_enc = nn.Sequential(
            nn.Linear(ctx_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.beam_stem = nn.Sequential(
            nn.Linear(beam_in, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        if use_codebook:
            self.codebook = nn.Embedding(256, 64)
            nn.init.normal_(self.codebook.weight, std=0.02)
            self.cb_drop = nn.Dropout(0.35)

        self.pblock1 = PanelConvBlock(64, 128)
        self.pblock2 = PanelConvBlock(64, 128)

        # Cross-panel attention at aligned intra-panel index pos (across 4 panels)
        self.xpanel_attn = nn.MultiheadAttention(64, num_heads=4, dropout=0.1, batch_first=True)
        self.xpanel_norm = nn.LayerNorm(64)

        # Global 32-token (4 panels x 8 groups) transformer
        self.tok_proj = nn.Linear(64, 128)
        self.tok_pos = nn.Parameter(torch.zeros(1, 32, 128))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.15,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.global_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.tok_back = nn.Linear(128, 64)
        self.post_norm = nn.LayerNorm(64)

        # Heads
        self.pi_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, n_modes),
        )
        self.ctx_beam_film = nn.Linear(128, 128)
        self.mode_head = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, n_modes),
        )
        self.gap_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, b_in, g_in):
        # b_in: (B, 256, 16), g_in: (B, ctx_in)
        B = b_in.shape[0]
        ctx = self.ctx_enc(g_in)  # (B, 128)

        h = self.beam_stem(b_in)  # (B, 256, 64)
        if self.use_codebook:
            h = h + self.cb_drop(self.codebook.weight).unsqueeze(0)

        # Intra-panel residual Conv1d
        hp = h.view(B * 4, 64, 64).transpose(1, 2)  # (B*4, 64_ch, 64_len)
        ctx4 = ctx.unsqueeze(1).expand(B, 4, 128).reshape(B * 4, 128)
        hp = self.pblock1(hp, ctx4)
        hp = self.pblock2(hp, ctx4)
        h = hp.transpose(1, 2).contiguous().view(B, 4, 64, 64)

        # Position-aligned cross-panel attention: (B*64, 4, 64)
        xa = h.permute(0, 2, 1, 3).reshape(B * 64, 4, 64)
        att_out, _ = self.xpanel_attn(xa, xa, xa, need_weights=False)
        xa = self.xpanel_norm(xa + att_out)
        h = xa.view(B, 64, 4, 64).permute(0, 2, 1, 3).contiguous()  # (B, 4, 64, 64)

        # Global 32-token transformer: average-pool 8 contiguous beams per group
        tok = h.view(B, 4, 8, 8, 64).mean(dim=3).view(B, 32, 64)  # (B, 32, 64)
        tok = self.tok_proj(tok) + self.tok_pos + ctx.unsqueeze(1)
        tok = self.global_tr(tok)
        tok_up = self.tok_back(tok).view(B, 4, 8, 1, 64).expand(B, 4, 8, 8, 64).reshape(B, 4, 64, 64)
        h = self.post_norm((h + tok_up).view(B, 256, 64))

        # Final FiLM conditioning with global context
        fg, fb = self.ctx_beam_film(ctx).chunk(2, dim=-1)
        h = h * (1.0 + fg.unsqueeze(1)) + fb.unsqueeze(1)

        pi_logits = self.pi_head(ctx)  # (B, M)
        z_modes = self.mode_head(h).transpose(1, 2).contiguous()  # (B, M, 256)
        gap_hat = torch.sigmoid(self.gap_head(h).squeeze(-1))  # (B, 256)
        return pi_logits, z_modes, gap_hat


def tempered_mixture_loss(pi_logits, z_modes, gap_hat, y_hit, y_gap_norm, sw, tau: float = 16.0):
    """Numerically stable FP32 mixture Bernoulli NLL + marginal BCE + deficit SmoothL1."""
    pi_logits = pi_logits.float()
    z_modes = z_modes.float()
    gap_hat = gap_hat.float()
    y_exp = y_hit[:, None, :].expand_as(z_modes)

    # Mode NLL: (B, M)
    bce_mode = F.binary_cross_entropy_with_logits(z_modes, y_exp, reduction="none").sum(dim=-1)
    log_pi = F.log_softmax(pi_logits, dim=-1)
    # Tempered log-sum-exp over M modes
    mix_nll = (-tau * torch.logsumexp(log_pi - bce_mode / tau, dim=-1)) / 256.0

    # Marginal probability BCE
    pi = F.softmax(pi_logits, dim=-1)
    p_modes = torch.sigmoid(z_modes)
    p_marg = torch.einsum("bm,bmc->bc", pi, p_modes).clamp(1e-6, 1.0 - 1e-6)
    marg_bce = F.binary_cross_entropy(p_marg, y_hit, reduction="none").mean(dim=-1)

    gap_loss = F.smooth_l1_loss(gap_hat, y_gap_norm, reduction="none").mean(dim=-1)
    per_sample = mix_nll + 2.0 * marg_bce + 0.5 * gap_loss
    return (per_sample * sw).sum() / sw.sum().clamp_min(1e-8)


def eval_set_utility(pi: torch.Tensor, P: torch.Tensor, g_hat: torch.Tensor, S: torch.Tensor, beta: float) -> torch.Tensor:
    """Exact U(S) = 1 - sum_m pi_m prod_{b in S} (1 - P_{m,b}) - beta * min_{b in S} g_hat[b]."""
    B, M, _ = P.shape
    k = S.shape[1]
    idx = S.unsqueeze(1).expand(B, M, k)
    P_s = torch.gather(P, 2, idx)
    miss = torch.prod(1.0 - P_s, dim=-1)
    hit = 1.0 - (pi * miss).sum(dim=-1)
    g_s = torch.gather(g_hat, 1, S).min(dim=-1).values
    return hit - beta * g_s


@torch.no_grad()
def submodular_greedy_swap(pi: torch.Tensor, P: torch.Tensor, g_hat: torch.Tensor, beta: float = 0.05, swap_passes: int = 3) -> torch.Tensor:
    """Vectorized 5-step greedy + 1-swap refinement over 256 beams (exact 5 unique beams)."""
    B, M, C = P.shape
    dev = P.device
    one_minus_P = 1.0 - P  # (B, M, 256)
    rem_miss = torch.ones((B, M), device=dev, dtype=P.dtype)
    cur_min_g = torch.ones((B,), device=dev, dtype=P.dtype)
    used = torch.zeros((B, C), device=dev, dtype=torch.bool)
    S = torch.empty((B, 5), device=dev, dtype=torch.long)
    row = torch.arange(B, device=dev)

    for step in range(5):
        w = (pi * rem_miss).unsqueeze(1)  # (B, 1, M)
        cand_miss = torch.bmm(w, one_minus_P).squeeze(1)  # (B, 256)
        cand_g = torch.minimum(cur_min_g.unsqueeze(-1), g_hat)
        cand_u = (1.0 - cand_miss) - beta * cand_g
        cand_u = cand_u.masked_fill(used, -1e9)
        best = cand_u.argmax(dim=1)
        S[:, step] = best
        used[row, best] = True
        rem_miss = rem_miss * one_minus_P[row, :, best]
        cur_min_g = torch.minimum(cur_min_g, g_hat[row, best])

    # 1-swap local refinement (monotone non-decreasing)
    for _ in range(swap_passes):
        changed_any = False
        cur_u = eval_set_utility(pi, P, g_hat, S, beta)
        for slot in range(5):
            # Product over the other 4 slots
            other_slots = [j for j in range(5) if j != slot]
            S_other = S[:, other_slots]
            P_other = torch.gather(P, 2, S_other.unsqueeze(1).expand(B, M, 4))
            miss_other = torch.prod(1.0 - P_other, dim=-1)  # (B, M)
            min_g_other = torch.gather(g_hat, 1, S_other).min(dim=-1).values

            w = (pi * miss_other).unsqueeze(1)
            cand_miss = torch.bmm(w, one_minus_P).squeeze(1)
            cand_g = torch.minimum(min_g_other.unsqueeze(-1), g_hat)
            cand_u = (1.0 - cand_miss) - beta * cand_g

            # Allow keeping current beam S[:, slot] or picking any unused beam
            used_other = torch.zeros((B, C), device=dev, dtype=torch.bool)
            used_other.scatter_(1, S_other, True)
            cand_u = cand_u.masked_fill(used_other, -1e9)

            best_b = cand_u.argmax(dim=1)
            best_u = cand_u[row, best_b]
            improve = best_u > cur_u + 1e-7
            if improve.any():
                S[improve, slot] = best_b[improve]
                cur_u = eval_set_utility(pi, P, g_hat, S, beta)
                changed_any = True
        if not changed_any:
            break
    return S


def fit_and_predict_panelmix(bundle_tr, eval_list, kind, seed, device, rgb_cache=None):
    """Train one PanelMixNet on GPU and predict (pi, P, g_hat) on each item in eval_list."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_codebook = kind in ("dual", "dual_rgb")
    use_rgb = kind == "dual_rgb"

    mh_tr = causal_multihorizon_features(bundle_tr["scenarios"], bundle_tr["ix"], "train")
    g_tr_raw = np.column_stack((features_b64(bundle_tr["x"], bundle_tr["order"], bundle_tr["base"]), mh_tr)).astype(np.float32)
    if use_rgb:
        rgb_tr = _f05_extract_rgb_for_bundle(rgb_cache, "train", bundle_tr["scenarios"], bundle_tr["ix"], "tempstill")
        g_tr_raw = np.column_stack((g_tr_raw, rgb_tr)).astype(np.float32)

    mean = g_tr_raw.mean(0, keepdims=True)
    std = np.maximum(g_tr_raw.std(0, keepdims=True), 1e-6)
    g_tr = ((g_tr_raw - mean) / std).astype(np.float32)
    b_tr = build_beam_features(bundle_tr["order"], bundle_tr["base"])

    p_tr = bundle_tr["p"]
    gap_tr = p_tr.max(1, keepdims=True) - p_tr
    y_hit_tr = (gap_tr <= 3.0).astype(np.float32)
    y_gap_tr = (np.clip(gap_tr, 0.0, 20.0) / 20.0).astype(np.float32)
    sw_tr = scenario_weights(bundle_tr["scenarios"]).astype(np.float32)

    model = PanelMixNet(ctx_in=g_tr.shape[1], beam_in=16, n_modes=16, use_codebook=use_codebook).to(device)
    if use_codebook:
        cb_params = [model.codebook.weight]
        other_params = [p for n, p in model.named_parameters() if n != "codebook.weight"]
        opt = torch.optim.AdamW([
            {"params": other_params, "weight_decay": 2e-2},
            {"params": cb_params, "weight_decay": 5e-2},
        ], lr=1.5e-3)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)

    epochs = 15
    batch_size = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    b_t = torch.from_numpy(b_tr)
    g_t = torch.from_numpy(g_tr)
    yh_t = torch.from_numpy(y_hit_tr)
    yg_t = torch.from_numpy(y_gap_tr)
    sw_t = torch.from_numpy(sw_tr)

    gen = torch.Generator().manual_seed(seed)
    n = len(b_t)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for idx in perm.split(batch_size):
            xb = b_t[idx].to(device, non_blocking=True)
            xg = g_t[idx].to(device, non_blocking=True)
            yh = yh_t[idx].to(device, non_blocking=True)
            yg = yg_t[idx].to(device, non_blocking=True)
            ws = sw_t[idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pi_l, z_m, gh = model(xb, xg)
            loss = tempered_mixture_loss(pi_l, z_m, gh, yh, yg, ws, tau=16.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for ev_item in eval_list:
            b_ev = build_beam_features(ev_item["order"], ev_item["base"])
            g_ev = ((ev_item["g_raw"] - mean) / std).astype(np.float32)
            pi_all, p_all, gh_all = [], [], []
            for start in range(0, len(b_ev), 512):
                xb = torch.from_numpy(b_ev[start:start + 512]).to(device)
                xg = torch.from_numpy(g_ev[start:start + 512]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pi_l, z_m, gh = model(xb, xg)
                pi_all.append(F.softmax(pi_l.float(), dim=-1).cpu())
                p_all.append(torch.sigmoid(z_m.float()).cpu())
                gh_all.append(gh.float().cpu())
            preds.append(dict(
                pi=torch.cat(pi_all, dim=0),
                P=torch.cat(p_all, dim=0),
                gap_hat=torch.cat(gh_all, dim=0),
            ))

    ckpt = dict(
        state={k: v.cpu() for k, v in model.state_dict().items()},
        mean=mean, std=std, kind=kind, ctx_in=g_tr.shape[1], use_codebook=use_codebook,
    )
    return ckpt, preds


def decode_panelmix_choices(pred_dict: dict, base: np.ndarray, mode: str, beta: float, margin: float, device: torch.device) -> np.ndarray:
    n = len(base)
    out = np.empty((n, 5), dtype="uint8")
    base_t = torch.from_numpy(base.astype(np.int64))
    for start in range(0, n, 1024):
        end = min(n, start + 1024)
        pi = pred_dict["pi"][start:end].to(device)
        P = pred_dict["P"][start:end].to(device)
        gh = pred_dict["gap_hat"][start:end].to(device)
        S_cand = submodular_greedy_swap(pi, P, gh, beta=beta, swap_passes=3)
        if mode == "cons":
            S_base = base_t[start:end].to(device)
            u_cand = eval_set_utility(pi, P, gh, S_cand, beta=beta)
            u_base = eval_set_utility(pi, P, gh, S_base, beta=beta)
            use = (u_cand - u_base) > margin
            S_final = torch.where(use.unsqueeze(-1), S_cand, S_base)
        else:
            S_final = S_cand
        out[start:end] = S_final.cpu().numpy().astype("uint8")
    return out


def _make_eval_item(x, order, base, scenarios, ix, split, rgb_cache=None, use_rgb=False, perm_seed=None):
    mh = causal_multihorizon_features(scenarios, ix, split)
    g_raw = np.column_stack((features_b64(x, order, base), mh)).astype(np.float32)
    if use_rgb:
        rgb_f = _f05_extract_rgb_for_bundle(rgb_cache, split, scenarios, ix, "tempstill", perm_seed=perm_seed)
        g_raw = np.column_stack((g_raw, rgb_f)).astype(np.float32)
    return dict(order=order, base=base, g_raw=g_raw)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v3_f12_gpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Family 12 PanelMixNet on {device}", flush=True)

    cache = build_crossfit_cache()
    val_bundle = load_val_bundle(verify_stage44=True)
    rgb_cache = build_rgb_cache()
    src_hashes = {**study_sources(), "protocol_v3": c.digest(PROTOCOL_V3), "f12_script": c.digest(Path(__file__).resolve())}

    # 1. Train 3 model kinds per inner pair once and cache OOF inner predictions
    inner_preds = {}
    model_kinds = ("equiv", "dual", "dual_rgb")
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        held_scenarios = [s for s in c.SCENARIOS if s not in pair]
        inner_preds[pair] = {}
        for kind in model_kinds:
            use_rgb = (kind == "dual_rgb")
            ev_list = [
                _make_eval_item(
                    cache["outer"][pair][h]["x"], cache["outer"][pair][h]["order"],
                    cache["outer"][pair][h]["base"], cache["outer"][pair][h]["scenarios"],
                    cache["outer"][pair][h]["ix"], "train", rgb_cache=rgb_cache, use_rgb=use_rgb,
                )
                for h in held_scenarios
            ]
            _, preds = fit_and_predict_panelmix(b_tr, ev_list, kind=kind, seed=218, device=device, rgb_cache=rgb_cache)
            inner_preds[pair][kind] = {h: pr for h, pr in zip(held_scenarios, preds)}
        print(f"F12 inner pair {pair} trained ({time.monotonic() - t0:.1f}s)", flush=True)

    # Save inner probs for F13 reuse if needed
    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    rgb_ctrl_picks = {sd: {} for sd in SEEDS}
    any_rgb_selected = False

    outer_probs_for_f13 = {s: {} for s in c.SCENARIOS}

    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            for cname, kind, dec_mode, beta, margin, _ in CONFIGS:
                pred_c = decode_panelmix_choices(inner_preds[pair][kind][held], ev["base"], dec_mode, beta, margin, device)
                cfg_scores[cname].append(score_inner_predictions(ev["p"], pred_c, ev["base"]))
        rep_name, inner_tbl = select_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        _, rep_kind, rep_mode, rep_beta, rep_margin, rep_rgb = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)
        if rep_rgb:
            any_rgb_selected = True

        parts = [cache["outer"][tuple(k for k in ids if k != w)][w] for w in ids]
        outer_b = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
        vc = val_bundle[s]
        ix = vc["ix"]
        sc_val = np.full(len(ix), s, dtype=np.int32)

        eval_items = [_make_eval_item(vc["x_long"], vc["order"][ix], vc["gps_base"][ix], sc_val, ix, "val",
                                      rgb_cache=rgb_cache, use_rgb=rep_rgb)]
        if rep_rgb:
            eval_items.append(_make_eval_item(vc["x_long"], vc["order"][ix], vc["gps_base"][ix], sc_val, ix, "val",
                                              rgb_cache=rgb_cache, use_rgb=True, perm_seed=218))

        seed_ckpts = {}
        for sd in SEEDS:
            ckpt, pred_list = fit_and_predict_panelmix(outer_b, eval_items, kind=rep_kind, seed=sd, device=device, rgb_cache=rgb_cache)
            seed_ckpts[sd] = ckpt
            pr_val = pred_list[0]
            outer_probs_for_f13[s][sd] = dict(
                pi=pr_val["pi"].numpy().astype(np.float32),
                P=pr_val["P"].numpy().astype(np.float32),
                gap_hat=pr_val["gap_hat"].numpy().astype(np.float32),
            )
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_panelmix_choices(pr_val, vc["gps_base"][ix], rep_mode, rep_beta, rep_margin, device)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)
            np.savez(OUT / f"probs{s}_seed{sd}.npz", **outer_probs_for_f13[s][sd])

            if rep_rgb:
                shuf_ids = vc["gps_base"].copy()
                shuf_ids[ix] = decode_panelmix_choices(pred_list[1], vc["gps_base"][ix], rep_mode, rep_beta, rep_margin, device)
                rgb_ctrl_picks[sd][s] = shuf_ids

        pt_path = OUT / f"fold{s}.pt"
        tmp = pt_path.with_suffix(".tmp")
        torch.save(seed_ckpts, tmp)
        tmp.replace(pt_path)
        meta = dict(
            train=ids,
            representative=rep_name,
            config=dict(kind=rep_kind, mode=rep_mode, beta=rep_beta, margin=rep_margin, use_rgb=rep_rgb),
            inner_table=inner_tbl,
            sha256=c.digest(pt_path),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F12 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_joblib_dump(inner_preds, OUT / "f12_inner_preds.joblib")
    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ref_picks = load_primary_ref_picks()["primary"]
    ev = evaluate_multiseed_picks(picks_by_seed, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label="f12_gpu_neural_setcover")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    passed, reasons = passes_operational_rule(agg)
    agg["op_pass"] = bool(passed)
    agg["op_reasons"] = "; ".join(reasons) if reasons else "PASS"

    sum_rows = [agg]
    seed_frames = [ev["seed_df"]]
    blk_frames = [ev["blocks"]]
    if any_rgb_selected and all(len(rgb_ctrl_picks[sd]) == 4 for sd in SEEDS):
        cev = evaluate_multiseed_picks(rgb_ctrl_picks, val_bundle, ref_picks_by_s=ref_picks, enforce_warmup=True, method_label="f12_gpu_neural_setcover__rgb_shuffled_eval")
        cagg = cev["summary"]
        cagg["elapsed_sec"] = agg["elapsed_sec"]
        cp, cr = passes_operational_rule(cagg)
        cagg["op_pass"] = bool(cp)
        cagg["op_reasons"] = "; ".join(cr) if cr else "PASS"
        sum_rows.append(cagg)
        seed_frames.append(cev["seed_df"])
        blk_frames.append(cev["blocks"])

    pd.DataFrame(sum_rows).to_csv(OUT / "summary.csv", index=False)
    pd.concat(seed_frames, ignore_index=True).to_csv(OUT / "seeds.csv", index=False)
    pd.concat(blk_frames, ignore_index=True).to_csv(OUT / "blocks.csv", index=False)

    print(
        f"\n[f12_gpu_neural_setcover] macro={agg['macro']:.5f}% (std={agg['macro_std']:.4f}) | "
        f"vs GPS={agg['delta_gps_pp']:+.4f} pp | vs Ref={agg['delta_ref_pp']:+.4f} pp | "
        f"LOSO_min={agg['loso_ref_min']:+.4f} pp | loss={agg['loss_db']:.4f} dB | "
        f"op={'PASS' if passed else 'MISS'} ({agg['op_reasons']}) | {agg['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
