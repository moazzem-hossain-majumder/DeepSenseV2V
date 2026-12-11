"""Family 17 (Conditional GPU): Strictly GPS-Anchored Residual Power Network over 173 Actions."""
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
    atomic_write_text,
    build_crossfit_cache,
    load_val_bundle,
    study_sources,
    update_status,
)
from src.study_v2_families import (
    causal_multihorizon_features,
    causal_sequence_ema,
    choose_from_scores,
    mine_anchors,
    scenario_weights,
)
from src.study_v3_f11 import OUT as F11_OUT, f11_build_action_sets, score_action_matrix
from src.study_v3_f14_power import (
    CAP_DB,
    OUT as F14_OUT,
    fit_f14_models,
    predict_f14_components,
    inner_score_power,
    select_power_representative,
)
from src.study_v4_common import PROTOCOL_V4, V4_ROOT, evaluate_against_champion, load_f14_picks
from src.study_v4_f16 import exact_set_targets

OUT = V4_ROOT / "f17_gpu_anchored_residual_net"

CONFIGS = [
    ("gpu_res_ex15_m005", 1.00, "gpu_excl", 0.15, 0.005, 1.00),
    ("gpu_res_ex15_m015", 1.00, "gpu_excl", 0.15, 0.015, 1.00),
    ("gpu_res_db15_m005", 1.00, "gpu_db", 1.5, 0.005, 1.00),
    ("blend_gpu30_f14_ex15", 0.30, "f11_excl", 0.15, 0.005, 1.00),
    ("blend_gpu50_f14_ex15", 0.50, "f11_excl", 0.15, 0.005, 1.00),
    ("blend_gpu30_f14_ema070", 0.30, "f11_excl", 0.15, 0.005, 0.70),
]


class ResBlock(nn.Module):
    def __init__(self, dim: int = 256, drop: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class AnchoredResNet173(nn.Module):
    def __init__(self, in_dim: int = 33, hidden: int = 256, out_dim: int = 173):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.b1 = ResBlock(hidden, 0.25)
        self.b2 = ResBlock(hidden, 0.25)
        self.b3 = ResBlock(hidden, 0.25)
        self.u_head = nn.Linear(hidden, out_dim)
        self.excl_head = nn.Linear(hidden, 1)
        self.gap_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.stem(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        return self.u_head(h), self.excl_head(h).squeeze(-1), torch.sigmoid(self.gap_head(h).squeeze(-1))


def fit_and_predict_resnet(xf_tr, p_tr, order_tr, base_tr, anc, sw_tr, eval_x_list, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = xf_tr.mean(0, keepdims=True)
    std = np.maximum(xf_tr.std(0, keepdims=True), 1e-6)
    xn = ((xf_tr - mean) / std).astype(np.float32)

    opts = f11_build_action_sets(order_tr, base_tr, anc)
    y_main, _ = exact_set_targets(p_tr, opts, base_tr)
    gap_k64 = np.clip(p_tr.max(1) - np.take_along_axis(p_tr, order_tr, 1).max(1), 0.0, CAP_DB).astype(np.float32)
    y_excl = (gap_k64 > 3.0).astype(np.float32)
    y_gap_norm = (gap_k64 / CAP_DB).astype(np.float32)

    net = AnchoredResNet173(in_dim=xn.shape[1], hidden=256, out_dim=opts.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-2)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.from_numpy(xn)
    yt = torch.from_numpy(y_main)
    et = torch.from_numpy(y_excl)
    gt = torch.from_numpy(y_gap_norm)
    wt = torch.from_numpy(sw_tr.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=gen)
        for idx in perm.split(512):
            xb = xt[idx].to(device, non_blocking=True)
            xb = xb + 0.03 * torch.randn_like(xb)
            yb = yt[idx].to(device, non_blocking=True)
            eb = et[idx].to(device, non_blocking=True)
            gb = gt[idx].to(device, non_blocking=True)
            wb = wt[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                u_hat, ex_l, g_hat = net(xb)
            u_hat, ex_l, g_hat = u_hat.float(), ex_l.float(), g_hat.float()
            loss_u = (wb[:, None] * F.smooth_l1_loss(u_hat, yb, reduction="none", beta=0.1)).mean()
            loss_ex = (wb * F.binary_cross_entropy_with_logits(ex_l, eb, reduction="none")).mean()
            loss_g = (wb * F.smooth_l1_loss(g_hat, gb, reduction="none", beta=0.1)).mean()
            loss = loss_u + 0.25 * loss_ex + 0.25 * loss_g
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

    net.eval()
    preds = []
    with torch.no_grad():
        for xv_raw in eval_x_list:
            xv = torch.from_numpy(((xv_raw - mean) / std).astype(np.float32)).to(device)
            u_h, ex_l, g_h = net(xv)
            preds.append(dict(
                u=u_h.cpu().numpy().astype(np.float32),
                ex=torch.sigmoid(ex_l).cpu().numpy().astype(np.float32),
                k64_db=(CAP_DB * g_h).cpu().numpy().astype(np.float32),
            ))
    ckpt = dict(state={k: v.cpu() for k, v in net.state_dict().items()}, mean=mean, std=std)
    return ckpt, preds


def decode_f17(gpu_pred, bin11, db14, cfg, order, base, anchors, scenarios, ix):
    _, w_gpu, gate_kind, gate_thr, tau, alpha = cfg
    opts = f11_build_action_sets(order, base, anchors)

    bin_mat = score_action_matrix(bin11, "blend", order, base, anchors, lam=1.5)
    db_proxy = dict(hl=db14["hl_db"], hr=db14["hr_db"], el=db14["el_db"], er=db14["er_db"])
    db_mat = score_action_matrix(db_proxy, "blend", order, base, anchors, lam=1.5) / CAP_DB
    f14_mat = 0.35 * bin_mat + 0.65 * db_mat

    mat = w_gpu * gpu_pred["u"] + (1.0 - w_gpu) * f14_mat
    if alpha < 0.999:
        mat = causal_sequence_ema(mat, scenarios, ix, alpha)

    cand = choose_from_scores(mat, opts, base, tau)
    if gate_kind == "gpu_excl":
        gate = gpu_pred["ex"] > gate_thr
    elif gate_kind == "gpu_db":
        gate = gpu_pred["k64_db"] > gate_thr
    else:
        gate = bin11["ex"] > gate_thr
    return np.where(gate[:, None], cand, base).astype("uint8")


def run_f17(cache: dict, val_bundle: dict, champ_picks: dict, champ_name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    update_status(active_job="running_study_v4_f17_gpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f11_comps = joblib.load(F11_OUT / "f11_cached_comps.joblib")
    src_hashes = {
        **study_sources(),
        "protocol_v4": c.digest(PROTOCOL_V4),
        "f17_script": c.digest(Path(__file__).resolve()),
    }
    mh_val = {s: causal_multihorizon_features(np.full(len(val_bundle[s]["ix"]), s, dtype=np.int32), val_bundle[s]["ix"], "val")
              for s in c.SCENARIOS}

    inner_preds = {}
    for pair in combinations(c.SCENARIOS, 2):
        b_tr = cache["inner"][pair]
        held_s = [s for s in c.SCENARIOS if s not in pair]
        mh_tr = causal_multihorizon_features(b_tr["scenarios"], b_tr["ix"], "train")
        xf33 = np.column_stack((features_b64(b_tr["x"], b_tr["order"], b_tr["base"]), mh_tr)).astype(np.float32)
        xf26 = features_b64(b_tr["x"], b_tr["order"], b_tr["base"])
        sw = scenario_weights(b_tr["scenarios"])
        anc = mine_anchors(b_tr["p"], b_tr["order"], b_tr["scenarios"], b_tr["blocks"], mode="scenario_balanced")

        ev_x33 = [np.column_stack((features_b64(cache["outer"][pair][h]["x"], cache["outer"][pair][h]["order"], cache["outer"][pair][h]["base"]),
                                   causal_multihorizon_features(cache["outer"][pair][h]["scenarios"], cache["outer"][pair][h]["ix"], "train"))).astype(np.float32)
                  for h in held_s]
        _, gpu_list = fit_and_predict_resnet(xf33, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, ev_x33, seed=218, device=device)
        m14 = fit_f14_models(xf26, b_tr["p"], b_tr["order"], b_tr["base"], anc, sw, seed=218)

        inner_preds[pair] = {}
        for idx_h, h in enumerate(held_s):
            ev = cache["outer"][pair][h]
            inner_preds[pair][h] = dict(
                anc=anc,
                gpu=gpu_list[idx_h],
                db14=predict_f14_components(m14, features_b64(ev["x"], ev["order"], ev["base"])),
            )
        print(f"F17 inner pair {pair} trained on {device} ({time.monotonic() - t0:.1f}s)", flush=True)

    fold_hashes = {}
    picks_by_seed = {sd: {} for sd in SEEDS}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        cfg_scores = {cfg[0]: [] for cfg in CONFIGS}
        for held in ids:
            pair = tuple(k for k in ids if k != held)
            ev = cache["outer"][pair][held]
            pk = inner_preds[pair][held]
            bin11 = f11_comps["inner"][pair][held]["comp"]
            for cfg in CONFIGS:
                pred_c = decode_f17(pk["gpu"], bin11, pk["db14"], cfg, ev["order"], ev["base"], pk["anc"], ev["scenarios"], ev["ix"])
                cfg_scores[cfg[0]].append(inner_score_power(ev["p"], pred_c))
        rep_name, inner_tbl = select_power_representative([(cfg[0], cfg_scores[cfg[0]]) for cfg in CONFIGS])
        rep_cfg = next(cfg for cfg in CONFIGS if cfg[0] == rep_name)

        parts = [cache["outer"][tuple(k for k in ids if k != w)][w] for w in ids]
        outer_b = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
        mh_tr = causal_multihorizon_features(outer_b["scenarios"], outer_b["ix"], "train")
        xf33 = np.column_stack((features_b64(outer_b["x"], outer_b["order"], outer_b["base"]), mh_tr)).astype(np.float32)
        sw = scenario_weights(outer_b["scenarios"])
        f11_meta = json.loads((F11_OUT / f"fold{s}.json").read_text(encoding="utf-8"))
        anc = f11_meta["anchors"]
        f14_art = joblib.load(F14_OUT / f"fold{s}.joblib")

        vc = val_bundle[s]
        ix = vc["ix"]
        sc_val = np.full(len(ix), s, dtype=np.int32)
        xv33 = np.column_stack((features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix]), mh_val[s])).astype(np.float32)
        xv26 = features_b64(vc["x_long"], vc["order"][ix], vc["gps_base"][ix])

        seed_ckpts = {}
        for sd in SEEDS:
            ckpt, g_list = fit_and_predict_resnet(xf33, outer_b["p"], outer_b["order"], outer_b["base"], anc, sw, [xv33], seed=sd, device=device)
            seed_ckpts[sd] = ckpt
            db14 = predict_f14_components(f14_art["seed_models"][sd], xv26)
            bin11 = f11_comps["val"][s][sd]
            full_ids = vc["gps_base"].copy()
            full_ids[ix] = decode_f17(g_list[0], bin11, db14, rep_cfg, vc["order"][ix], vc["gps_base"][ix], anc, sc_val, ix)
            picks_by_seed[sd][s] = full_ids
            np.savez(OUT / f"choices{s}_seed{sd}.npz", primary=full_ids)

        pt_path = OUT / f"fold{s}.pt"
        tmp = pt_path.with_suffix(".tmp")
        torch.save(seed_ckpts, tmp)
        tmp.replace(pt_path)
        meta = dict(
            train=ids, representative=rep_name, anchors=anc,
            config=dict(w_gpu=rep_cfg[1], gate_kind=rep_cfg[2], gate_thr=rep_cfg[3], tau=rep_cfg[4], ema_alpha=rep_cfg[5]),
            inner_table=inner_tbl, sha256=c.digest(pt_path),
        )
        mpath = OUT / f"fold{s}.json"
        atomic_write_text(mpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(mpath)
        print(f"F17 fold {s}: rep={rep_name} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_write_text(OUT / "freeze.json", json.dumps({"files": src_hashes, "folds": fold_hashes}, indent=2) + "\n")

    ev = evaluate_against_champion(picks_by_seed, val_bundle, champ_picks, champ_name, "f17_gpu_anchored_residual_net")
    agg = ev["summary"]
    agg["elapsed_sec"] = round(time.monotonic() - t0, 2)
    pd.DataFrame([agg]).to_csv(OUT / "summary.csv", index=False)
    ev["seed_df"].to_csv(OUT / "seeds.csv", index=False)
    print(
        f"\n[f17] 3dB={agg['hit_3db']:.4f}% | 1dB={agg['hit_1db']:.4f}% | APL={agg['apl_db']:.4f} dB | "
        f"vs {champ_name}: d3={agg['delta_3db_vs_C']:+.4f}, dAPL={agg['delta_apl_vs_C']:+.4f} CI[{agg['apl_C_lo']:+.4f},{agg['apl_C_hi']:+.4f}] | "
        f"verdict={'WIN' if agg['v4_win'] else 'MISS'} ({agg['elapsed_sec']}s)",
        flush=True,
    )
    return agg, picks_by_seed


if __name__ == "__main__":
    cache = build_crossfit_cache()
    vb = load_val_bundle(verify_stage44=True)
    run_f17(cache, vb, load_f14_picks(), "f14_power_aware_f11")
