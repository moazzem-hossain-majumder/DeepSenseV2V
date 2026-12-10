"""Shared leak-free cross-fit cache, invariants, evaluation, and tracker utilities for Study V2."""
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from src import beyond64 as b64
from src.beyond64 import c, tr, REL, PAIRS, generate as generate_b64, features as features_b64

ROOT = c.ROOT
CACHE_DIR = ROOT / "results/study_v2_cache"
STATUS_PATH = ROOT / "results/antigravity_status.json"
TRACKER_PATH = ROOT / "paper/ANTIGRAVITY_TRACKER.md"
PROTOCOL_PATH = ROOT / "paper/STUDY_V2_FAMILIES.md"
SEEDS = (218, 42, 7)

GPS_REF_MACRO = 84.80455770680683
GPS_REF_LOSS_DB = 4.596701278236173
INITIAL_REF = {
    "name": "beyond64_v1/primary",
    "macro": 87.6206742123697,
    "loss_db": 2.6669062792768687,
    "scenarios": {
        36: 88.1588999236058,
        37: 98.31345125462772,
        38: 86.1556743909685,
        39: 77.85467128027682,
    },
}
EXPLORATORY_HIGH_MACRO = 89.35877175496552


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_joblib_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    joblib.dump(obj, tmp)
    tmp.replace(path)


def update_status(**kwargs) -> dict:
    if STATUS_PATH.exists():
        state = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    else:
        state = {}
    state.update(kwargs)
    state["heartbeat_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    atomic_write_text(STATUS_PATH, json.dumps(state, indent=2) + "\n")
    return state


def verify_isolated_shards() -> dict:
    hashes = {}
    for s in c.SCENARIOS:
        for split in ("train", "val"):
            p = c.DEST / f"{split}_{s}.npz"
            h = c.digest(p)
            expected = p.with_suffix(".sha256").read_text(encoding="utf-8").strip()
            assert h == expected, f"Shard SHA-256 mismatch for {p}"
            hashes[f"{split}_{s}"] = h
    return hashes


def study_sources() -> dict:
    return {
        **b64.sources(),
        "study_v2_common": c.digest(Path(__file__).resolve()),
        "study_v2_protocol": c.digest(PROTOCOL_PATH),
    }


def _fit_subset_offset_base(d_sub, p_sub):
    offset = int(np.take_along_axis(p_sub, (d_sub.argmin(1)[:, None] + np.arange(256)) % 256, 1).mean(0).argmax())
    order = c.ranking(d_sub, offset)
    base = c.optimal(np.take_along_axis(p_sub, order[:, :20], 1) - p_sub.max(1, keepdims=True) >= -3)
    return offset, base


def _inner_pair_block_crossfit(pair):
    """Cross-fit shift_9 GPS model inside a 2-scenario pair using intact recording blocks (3 groups)."""
    u, v = pair
    raw_meta = {}
    block_groups = {}
    for s in pair:
        z, d, p, b, _ = c.data(s, "train")
        raw_x = tr.raw(s)
        uniq = np.sort(np.unique(b))
        grp_map = {int(blk): int(idx % 3) for idx, blk in enumerate(uniq)}
        bg = np.array([grp_map[int(blk)] for blk in b], dtype=int)
        raw_meta[s] = (z, d, p, b, raw_x)
        block_groups[s] = bg

    oof_x, oof_order, oof_base, oof_p, oof_b, oof_s, oof_ix = [], [], [], [], [], [], []
    for g in range(3):
        d_fit, p_fit = [], []
        for s in pair:
            _, d, p, _, _ = raw_meta[s]
            m = block_groups[s] != g
            d_fit.append(d[m])
            p_fit.append(p[m])
        offset, base = _fit_subset_offset_base(np.concatenate(d_fit), np.concatenate(p_fit))
        config = dict(offset=offset, base=base)

        fit_x, fit_y = [], []
        val_parts = {}
        for s in pair:
            z, d, p, b, raw_x = raw_meta[s]
            ix, _, x, opts, y = tr.design(z, d, p, raw_x, 9, config)
            bg_ix = block_groups[s][ix]
            m_fit = bg_ix != g
            m_val = bg_ix == g
            fit_x.append(x[m_fit])
            fit_y.append(y[m_fit])
            val_parts[s] = (x[m_val], c.ranking(d[ix[m_val]], offset).astype("uint8"),
                            opts[m_val], p[ix[m_val]], b[ix[m_val]], ix[m_val])

        gps_m = c.model(np.concatenate(fit_x), np.concatenate(fit_y), 500)
        for s in pair:
            xv, ov, optsv, pv, bv, ixv = val_parts[s]
            choices = optsv[np.arange(len(xv)), c.choose(gps_m.predict(xv), 0.0)]
            oof_x.append(xv)
            oof_order.append(ov)
            oof_base.append(choices.astype("uint8"))
            oof_p.append(pv)
            oof_b.append(bv)
            oof_s.append(np.full(len(xv), s, dtype=np.int32))
            oof_ix.append(ixv.astype(np.int32))

    return dict(
        x=np.concatenate(oof_x),
        order=np.concatenate(oof_order),
        base=np.concatenate(oof_base),
        p=np.concatenate(oof_p),
        blocks=np.concatenate(oof_b),
        scenarios=np.concatenate(oof_s),
        ix=np.concatenate(oof_ix),
    )


def _outer_pair_crossfit(pair):
    """Exact beyond64.crossfit(pair) plus block, scenario, and raw ix metadata."""
    _, _, offset, base = c.prepare(pair)
    config = dict(offset=offset, base=base)
    train_parts = [tr.design(*c.train(i), tr.raw(i), 9, config) for i in pair]
    model = c.model(np.concatenate([a[2] for a in train_parts]),
                    np.concatenate([a[4] for a in train_parts]), 500)
    result = {}
    for s in c.SCENARIOS:
        if s in pair:
            continue
        z, d, p, b, _ = c.data(s, "train")
        ix, _, x, options, _ = tr.design(z, d, p, tr.raw(s), 9, config)
        choices = options[np.arange(len(ix)), c.choose(model.predict(x), 0.0)]
        result[s] = dict(
            x=x,
            order=c.ranking(d[ix], offset).astype("uint8"),
            base=choices.astype("uint8"),
            p=p[ix],
            blocks=b[ix],
            scenarios=np.full(len(ix), s, dtype=np.int32),
            ix=ix.astype(np.int32),
        )
    return result


def build_crossfit_cache(force: bool = False) -> dict:
    """Build or verify cached outer-pair and intact-block inner-pair cross-fit bundles."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    verify_isolated_shards()
    meta_path = CACHE_DIR / "cache_manifest.json"
    src_hashes = {
        "beyond64": b64.sources()["beyond"],
        "trajectory": c.digest(ROOT / "src/trajectory_v1.py"),
        "context": c.digest(ROOT / "src/context_v1.py"),
        "common": c.digest(Path(__file__).resolve()),
        **{f"train_{s}": c.digest(c.DEST / f"train_{s}.sha256") for s in c.SCENARIOS},
    }
    outer_path = CACHE_DIR / "outer_pairs.joblib"
    inner_path = CACHE_DIR / "inner_pairs.joblib"

    if (not force) and meta_path.exists() and outer_path.exists() and inner_path.exists():
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            manifest.get("sources") == src_hashes
            and c.digest(outer_path) == manifest.get("outer_sha256")
            and c.digest(inner_path) == manifest.get("inner_sha256")
        ):
            return dict(
                outer=joblib.load(outer_path),
                inner=joblib.load(inner_path),
                manifest=manifest,
            )

    t0 = time.monotonic()
    update_status(active_job="building_crossfit_cache")
    outer = {}
    inner = {}
    for pair in combinations(c.SCENARIOS, 2):
        outer[pair] = _outer_pair_crossfit(pair)
        inner[pair] = _inner_pair_block_crossfit(pair)
        print(f"Cached outer & inner block cross-fit for pair {pair} ({time.monotonic() - t0:.1f}s)", flush=True)

    atomic_joblib_dump(outer, outer_path)
    atomic_joblib_dump(inner, inner_path)
    manifest = dict(
        sources=src_hashes,
        outer_sha256=c.digest(outer_path),
        inner_sha256=c.digest(inner_path),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    atomic_write_text(meta_path, json.dumps(manifest, indent=2) + "\n")
    return dict(outer=outer, inner=inner, manifest=manifest)


def load_val_context(s: int, verify_stage44: bool = True) -> dict:
    """Load isolated val shard, frozen shift_9 baseline, and stage44 profile verification."""
    config = json.loads((tr.PRIOR / f"fold{s}.json").read_text(encoding="utf-8"))
    z, d, p, b, _ = c.data(s, "val")
    if verify_stage44:
        with np.load(ROOT / f"results/conservative_v1/stage44/baseline_without{s}_unseen.npz") as ref:
            np.testing.assert_array_equal(p, ref["profiles"])
    with np.load(c.DEST / f"val_{s}.npz") as f:
        raw = f["gps"], f["times"], f["rows"]
    ix, x_short, x_long, _, _ = tr.design(z, d, p, raw, 9, config)
    order = c.ranking(d, config["offset"]).astype("uint8")
    with np.load(tr.OUT / f"choices{s}.npz") as arch:
        gps_base = arch["shift_9"].astype("uint8")
    assert (gps_base[:, :, None] == order[:, None, :]).any(2).all()
    return dict(
        scenario=s,
        config=config,
        z=z,
        d=d,
        p=p,
        blocks=b,
        raw=raw,
        ix=ix,
        x_short=x_short,
        x_long=x_long,
        order=order,
        gps_base=gps_base,
    )


def load_val_bundle(verify_stage44: bool = True) -> dict:
    verify_isolated_shards()
    return {s: load_val_context(s, verify_stage44=verify_stage44) for s in c.SCENARIOS}


def load_primary_ref_picks() -> dict:
    """Load archived beyond64_v1/primary and gps picks per scenario."""
    out = {"gps": {}, "primary": {}, "fixed": {}, "relative": {}}
    for s in c.SCENARIOS:
        with np.load(b64.OUT / f"choices{s}.npz") as a:
            for k in out:
                out[k][s] = a[k].astype("uint8")
    return out


def verify_five_beam_invariants(ids: np.ndarray, gps_base: np.ndarray = None,
                                enforce_warmup: bool = True) -> None:
    assert ids.ndim == 2 and ids.shape[1] == 5, f"Bad shape {ids.shape}"
    assert np.issubdtype(ids.dtype, np.integer)
    assert ids.min() >= 0 and ids.max() <= 255
    s_ids = np.sort(ids.astype(int), axis=1)
    assert (np.diff(s_ids, axis=1) > 0).all(), "Duplicate beam inside 5-beam set"
    if enforce_warmup and gps_base is not None:
        warmup = np.arange(len(ids)) % 187 < 8
        np.testing.assert_array_equal(ids[warmup], gps_base[warmup])


def evaluate_single_picks(picks_by_s: dict, val_bundle: dict,
                          ref_picks_by_s: dict = None,
                          enforce_warmup: bool = True,
                          seed_label=None, method_label: str = "method") -> dict:
    """Evaluate one 5-beam prediction dictionary {s: (N, 5)} across scenarios and blocks."""
    rng = np.random.default_rng(218)
    stats_rows = []
    block_rows = []
    boot_samples = defaultdict(list)

    if ref_picks_by_s is None:
        ref_picks_by_s = load_primary_ref_picks()["primary"]

    for s in c.SCENARIOS:
        vc = val_bundle[s]
        p = vc["p"]
        b = vc["blocks"]
        order = vc["order"]
        gps_base = vc["gps_base"]
        ids = picks_by_s[s].astype("uint8")
        ref_ids = ref_picks_by_s[s].astype("uint8")
        verify_five_beam_invariants(ids, gps_base=gps_base, enforce_warmup=enforce_warmup)

        row_ix = np.arange(len(p))[:, None]
        pmax = p.max(1)
        gap_gps = pmax - p[row_ix, gps_base].max(1)
        gap_ref = pmax - p[row_ix, ref_ids].max(1)
        gap_ids = pmax - p[row_ix, ids].max(1)

        hit_gps = gap_gps <= 3.0
        hit_ref = gap_ref <= 3.0
        hit_ids = gap_ids <= 3.0
        severe = gap_ids > 10.0

        excluded = (pmax - np.take_along_axis(p, order, 1).max(1)) > 3.0
        outside_k64 = (~(ids[:, :, None] == order[:, None, :]).any(2)).sum(1)
        changed_slots = (ids != gps_base).sum(1)
        is_fallback = np.all(ids == gps_base, axis=1)

        blocks, n_blk = np.unique(b, return_counts=True)
        draws = rng.integers(len(n_blk), size=(4000, len(n_blk)))
        for lbl, h_arr in (("ids", hit_ids), ("gps", hit_gps), ("ref", hit_ref)):
            counts = np.array([int(h_arr[b == blk].sum()) for blk in blocks])
            boot_samples[lbl].append(100.0 * counts[draws].sum(1) / n_blk[draws].sum(1))

        for blk in blocks:
            m = b == blk
            block_rows.append(dict(
                method=method_label,
                seed=seed_label if seed_label is not None else -1,
                scenario=int(s),
                block=int(blk),
                n=int(m.sum()),
                hits=int(hit_ids[m].sum()),
                gps_hits=int(hit_gps[m].sum()),
                ref_hits=int(hit_ref[m].sum()),
                excluded=int((m & excluded).sum()),
                rescued=int((m & excluded & hit_ids).sum()),
                gains=int((m & hit_ids & ~hit_gps).sum()),
                losses=int((m & ~hit_ids & hit_gps).sum()),
                one=int((m & (changed_slots == 1)).sum()),
                two=int((m & (changed_slots == 2)).sum()),
                fallback=int((m & is_fallback).sum()),
                severe=int((m & severe).sum()),
            ))

        stats_rows.append(dict(
            scenario=int(s),
            n=len(p),
            pct=float(100.0 * hit_ids.mean()),
            gps_pct=float(100.0 * hit_gps.mean()),
            ref_pct=float(100.0 * hit_ref.mean()),
            loss_db=float(gap_ids.mean(dtype="d")),
            ref_loss_db=float(gap_ref.mean(dtype="d")),
            severe_pct=float(100.0 * severe.mean()),
            fallback_pct=float(100.0 * is_fallback.mean()),
            outside_k64_one=int((outside_k64 == 1).sum()),
            outside_k64_two=int((outside_k64 == 2).sum()),
        ))

    sdf = pd.DataFrame(stats_rows).set_index("scenario")
    bdf = pd.DataFrame(block_rows)

    macro = float(sdf["pct"].mean())
    gps_macro = float(sdf["gps_pct"].mean())
    ref_macro = float(sdf["ref_pct"].mean())
    loss_db = float(sdf["loss_db"].mean())
    ref_loss_db = float(sdf["ref_loss_db"].mean())

    delta_gps = np.mean(boot_samples["ids"], axis=0) - np.mean(boot_samples["gps"], axis=0)
    delta_ref = np.mean(boot_samples["ids"], axis=0) - np.mean(boot_samples["ref"], axis=0)
    lo_gps, hi_gps = np.percentile(delta_gps, [2.5, 97.5])
    lo_ref, hi_ref = np.percentile(delta_ref, [2.5, 97.5])

    loso_gps = {}
    loso_ref = {}
    for omit_s in c.SCENARIOS:
        keep = [k for k in c.SCENARIOS if k != omit_s]
        loso_gps[omit_s] = float(sdf.loc[keep, "pct"].mean() - sdf.loc[keep, "gps_pct"].mean())
        loso_ref[omit_s] = float(sdf.loc[keep, "pct"].mean() - sdf.loc[keep, "ref_pct"].mean())

    summary = dict(
        method=method_label,
        seed=seed_label if seed_label is not None else -1,
        s36=float(sdf.loc[36, "pct"]),
        s37=float(sdf.loc[37, "pct"]),
        s38=float(sdf.loc[38, "pct"]),
        s39=float(sdf.loc[39, "pct"]),
        macro=macro,
        loss_db=loss_db,
        severe_pct=float(sdf["severe_pct"].mean()),
        fallback_pct=float(sdf["fallback_pct"].mean()),
        delta_gps_pp=macro - gps_macro,
        gps_lo=float(lo_gps),
        gps_hi=float(hi_gps),
        delta_ref_pp=macro - ref_macro,
        ref_lo=float(lo_ref),
        ref_hi=float(hi_ref),
        loss_vs_ref_db=loss_db - ref_loss_db,
        wins_vs_ref=int(sum(sdf.loc[s, "pct"] > sdf.loc[s, "ref_pct"] for s in c.SCENARIOS)),
        wins_vs_gps=int(sum(sdf.loc[s, "pct"] > sdf.loc[s, "gps_pct"] for s in c.SCENARIOS)),
        loso_gps_omit36=loso_gps[36],
        loso_gps_omit37=loso_gps[37],
        loso_gps_omit38=loso_gps[38],
        loso_gps_omit39=loso_gps[39],
        loso_ref_omit36=loso_ref[36],
        loso_ref_omit37=loso_ref[37],
        loso_ref_omit38=loso_ref[38],
        loso_ref_omit39=loso_ref[39],
        loso_ref_min=float(min(loso_ref.values())),
        loso_gps_min=float(min(loso_gps.values())),
        one=int(bdf["one"].sum()),
        two=int(bdf["two"].sum()),
        excluded=int(bdf["excluded"].sum()),
        rescued=int(bdf["rescued"].sum()),
        gains=int(bdf["gains"].sum()),
        losses=int(bdf["losses"].sum()),
    )
    return dict(summary=summary, blocks=bdf, boot=boot_samples)


def evaluate_multiseed_picks(picks_by_seed: dict, val_bundle: dict,
                             ref_picks_by_s: dict = None,
                             enforce_warmup: bool = True,
                             method_label: str = "method") -> dict:
    """Evaluate matched seeds independently and aggregate seed-mean + block-bootstrap CIs."""
    seed_summaries = []
    block_frames = []
    boot_ids, boot_gps, boot_ref = [], [], []
    for seed, picks in picks_by_seed.items():
        ev = evaluate_single_picks(
            picks, val_bundle, ref_picks_by_s=ref_picks_by_s,
            enforce_warmup=enforce_warmup, seed_label=seed, method_label=method_label,
        )
        seed_summaries.append(ev["summary"])
        block_frames.append(ev["blocks"])
        boot_ids.append(np.mean(ev["boot"]["ids"], axis=0))
        boot_gps.append(np.mean(ev["boot"]["gps"], axis=0))
        boot_ref.append(np.mean(ev["boot"]["ref"], axis=0))

    seed_df = pd.DataFrame(seed_summaries)
    blocks_df = pd.concat(block_frames, ignore_index=True)

    mean_ids_draws = np.mean(boot_ids, axis=0)
    mean_gps_draws = np.mean(boot_gps, axis=0)
    mean_ref_draws = np.mean(boot_ref, axis=0)
    lo_gps, hi_gps = np.percentile(mean_ids_draws - mean_gps_draws, [2.5, 97.5])
    lo_ref, hi_ref = np.percentile(mean_ids_draws - mean_ref_draws, [2.5, 97.5])

    s36 = float(seed_df["s36"].mean())
    s37 = float(seed_df["s37"].mean())
    s38 = float(seed_df["s38"].mean())
    s39 = float(seed_df["s39"].mean())
    macro = float(seed_df["macro"].mean())
    loss_db = float(seed_df["loss_db"].mean())

    ref_s = {s: INITIAL_REF["scenarios"][s] for s in c.SCENARIOS} if ref_picks_by_s is None else None
    if ref_picks_by_s is not None:
        # Compute exact ref rates from passed picks
        ref_eval = evaluate_single_picks(ref_picks_by_s, val_bundle, ref_picks_by_s=ref_picks_by_s,
                                         enforce_warmup=False, method_label="ref")
        ref_s = {s: ref_eval["summary"][f"s{s}"] for s in c.SCENARIOS}
        ref_macro = ref_eval["summary"]["macro"]
        ref_loss_db = ref_eval["summary"]["loss_db"]
    else:
        ref_macro = INITIAL_REF["macro"]
        ref_loss_db = INITIAL_REF["loss_db"]

    gps_eval = evaluate_single_picks({s: val_bundle[s]["gps_base"] for s in c.SCENARIOS},
                                     val_bundle, ref_picks_by_s=ref_picks_by_s,
                                     enforce_warmup=False, method_label="gps")["summary"]

    cur_s = {36: s36, 37: s37, 38: s38, 39: s39}
    loso_gps = {omit_s: float(np.mean([cur_s[k] for k in c.SCENARIOS if k != omit_s]) -
                              np.mean([gps_eval[f"s{k}"] for k in c.SCENARIOS if k != omit_s]))
                for omit_s in c.SCENARIOS}
    loso_ref = {omit_s: float(np.mean([cur_s[k] for k in c.SCENARIOS if k != omit_s]) -
                              np.mean([ref_s[k] for k in c.SCENARIOS if k != omit_s]))
                for omit_s in c.SCENARIOS}

    agg = dict(
        method=method_label,
        seeds=",".join(str(k) for k in picks_by_seed),
        s36=s36,
        s37=s37,
        s38=s38,
        s39=s39,
        macro=macro,
        macro_std=float(seed_df["macro"].std(ddof=1)) if len(seed_df) > 1 else 0.0,
        loss_db=loss_db,
        severe_pct=float(seed_df["severe_pct"].mean()),
        fallback_pct=float(seed_df["fallback_pct"].mean()),
        delta_gps_pp=macro - gps_eval["macro"],
        gps_lo=float(lo_gps),
        gps_hi=float(hi_gps),
        delta_ref_pp=macro - ref_macro,
        ref_lo=float(lo_ref),
        ref_hi=float(hi_ref),
        delta_exp_high_pp=macro - EXPLORATORY_HIGH_MACRO,
        loss_vs_ref_db=loss_db - ref_loss_db,
        wins_vs_ref=int(sum(cur_s[s] > ref_s[s] for s in c.SCENARIOS)),
        wins_vs_gps=int(sum(cur_s[s] > gps_eval[f"s{s}"] for s in c.SCENARIOS)),
        loso_gps_omit36=loso_gps[36],
        loso_gps_omit37=loso_gps[37],
        loso_gps_omit38=loso_gps[38],
        loso_gps_omit39=loso_gps[39],
        loso_ref_omit36=loso_ref[36],
        loso_ref_omit37=loso_ref[37],
        loso_ref_omit38=loso_ref[38],
        loso_ref_omit39=loso_ref[39],
        loso_ref_min=float(min(loso_ref.values())),
        loso_gps_min=float(min(loso_gps.values())),
        one=float(seed_df["one"].mean()),
        two=float(seed_df["two"].mean()),
        excluded=int(seed_df["excluded"].iloc[0]),
        rescued=float(seed_df["rescued"].mean()),
        gains=float(seed_df["gains"].mean()),
        losses=float(seed_df["losses"].mean()),
    )
    return dict(summary=agg, seed_df=seed_df, blocks=blocks_df)


def passes_operational_rule(summary: dict) -> tuple[bool, list[str]]:
    reasons = []
    if summary["delta_ref_pp"] < 0.20:
        reasons.append(f"delta_ref_pp={summary['delta_ref_pp']:+.4f} < +0.20")
    if summary["wins_vs_ref"] < 3:
        reasons.append(f"wins_vs_ref={summary['wins_vs_ref']} < 3")
    if summary["loso_ref_min"] <= 0.0:
        reasons.append(f"loso_ref_min={summary['loso_ref_min']:+.4f} <= 0")
    if summary["loss_vs_ref_db"] > 0.10:
        reasons.append(f"loss_vs_ref_db={summary['loss_vs_ref_db']:+.4f} > +0.10")
    return (len(reasons) == 0), reasons


if __name__ == "__main__":
    out = build_crossfit_cache()
    print("Cache ready:", json.dumps(out["manifest"], indent=2))
