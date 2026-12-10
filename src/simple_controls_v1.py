"""Matched simple five-probe constant and non-GPS controls fitted strictly on outer training folds."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.beyond64 import c, tr, REL, PAIRS
from src.adaptive_width import improve
from src.study_v2_common import (
    ROOT,
    GPS_REF_MACRO,
    build_crossfit_cache,
    load_val_bundle,
    evaluate_single_picks,
    atomic_write_text,
    update_status,
)

OUT = ROOT / "results/controls_v1"


def _fit_const_single(p, order, base, allow_inside_k64=False, post_warmup_only=True, ix=None):
    best_key = None
    best_choice = None
    row_ix = np.arange(len(p))[:, None]
    pmax = p.max(1)
    useful = (pmax[:, None] - p) <= 3.0
    in_k64 = np.zeros((len(p), 256), dtype=bool)
    np.put_along_axis(in_k64, order, True, axis=1)
    in_base = np.zeros((len(p), 256), dtype=bool)
    np.put_along_axis(in_base, base, True, axis=1)

    elig = np.ones(len(p), dtype=bool)
    if post_warmup_only and ix is not None:
        pass  # outer training cache `ix` only has post-warmup windows

    base_vals = p[row_ix, base]
    for bm in range(256):
        ok = (~in_base[:, bm]) if allow_inside_k64 else (~in_k64[:, bm])
        ok = ok & elig
        for slot in range(5):
            cand_vals = base_vals.copy()
            cand_vals[ok, slot] = p[ok, bm]
            best_vals = cand_vals.max(1)
            gap = pmax - best_vals
            hits = int((gap <= 3.0).sum())
            neg_loss = -float(gap.mean(dtype="d"))
            key = (hits, neg_loss, -bm, -slot)
            if best_key is None or key > best_key:
                best_key = key
                best_choice = (bm, slot, hits, -neg_loss)
    return best_choice


def _fit_const_pair(p, order, base):
    row_ix = np.arange(len(p))[:, None]
    pmax = p.max(1)
    in_k64 = np.zeros((len(p), 256), dtype=bool)
    np.put_along_axis(in_k64, order, True, axis=1)
    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]

    # First find top-16 candidate beams by K64-exclusion rescue hits to keep pair search exact & fast
    base_hit = (pmax - p[row_ix, base].max(1)) <= 3.0
    miss_excl = (~base_hit) & (~np.take_along_axis((pmax[:, None] - p) <= 3.0, order, 1).any(1))
    useful = (pmax[:, None] - p) <= 3.0
    rescue_scores = (useful[miss_excl]).sum(0)
    top_beams = np.argsort(-rescue_scores)[:16].tolist()

    # Replace slot values template
    kept_mask = np.ones((len(p), 5), dtype=bool)
    kept_mask[np.arange(len(p))[:, None], far] = False
    kept3 = np.sort(np.where(kept_mask)[1].reshape(len(p), 3))
    kept_vals = p[row_ix, base[np.arange(len(p))[:, None], kept3]].max(1)
    base_max = p[row_ix, base].max(1)

    best_key = None
    best_pair = None
    for idx_i, b1 in enumerate(top_beams):
        for b2 in top_beams[idx_i + 1:]:
            ok = (~in_k64[:, b1]) & (~in_k64[:, b2])
            pair_max = np.maximum(kept_vals, np.maximum(p[:, b1], p[:, b2]))
            best_vals = np.where(ok, pair_max, base_max)
            gap = pmax - best_vals
            hits = int((gap <= 3.0).sum())
            neg_loss = -float(gap.mean(dtype="d"))
            key = (hits, neg_loss, -b1, -b2)
            if best_key is None or key > best_key:
                best_key = key
                best_pair = (b1, b2, hits, -neg_loss)
    return best_pair


def _fit_fixed_5_nogps(p):
    useful = (p.max(1, keepdims=True) - p) <= 3.0
    bits = [int.from_bytes(np.packbits(col).tobytes(), "big") for col in useful.T]
    union = 0
    greedy = []
    for _ in range(5):
        j = max((j for j in range(256) if j not in greedy), key=lambda k: (union | bits[k]).bit_count())
        greedy.append(j)
        union |= bits[j]
    score, best_set = improve(bits, greedy)
    return list(best_set), int(score)


def _fit_fixed_rel_offset(p, order, base):
    center = order[:, :1].astype(int)
    row_ix = np.arange(len(p))[:, None]
    pmax = p.max(1)
    in_k64 = np.zeros((len(p), 256), dtype=bool)
    np.put_along_axis(in_k64, order, True, axis=1)
    base_vals = p[row_ix, base]

    best_key = None
    best_choice = None
    for rel in REL:
        beam = (center[:, 0] + rel) % 256
        ok = ~in_k64[np.arange(len(p)), beam]
        p_cand = p[np.arange(len(p)), beam]
        for slot in range(5):
            cand_vals = base_vals.copy()
            cand_vals[ok, slot] = p_cand[ok]
            gap = pmax - cand_vals.max(1)
            hits = int((gap <= 3.0).sum())
            neg_loss = -float(gap.mean(dtype="d"))
            key = (hits, neg_loss, -abs(rel), -slot)
            if best_key is None or key > best_key:
                best_key = key
                best_choice = (int(rel), int(slot), hits, -neg_loss)
    return best_choice


def _fit_fixed_rel_pair(p, order, base):
    center = order[:, :1].astype(int)
    row_ix = np.arange(len(p))[:, None]
    pmax = p.max(1)
    in_k64 = np.zeros((len(p), 256), dtype=bool)
    np.put_along_axis(in_k64, order, True, axis=1)
    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]

    kept_mask = np.ones((len(p), 5), dtype=bool)
    kept_mask[np.arange(len(p))[:, None], far] = False
    kept3 = np.sort(np.where(kept_mask)[1].reshape(len(p), 3))
    kept_vals = p[row_ix, base[np.arange(len(p))[:, None], kept3]].max(1)
    base_max = p[row_ix, base].max(1)

    best_key = None
    best_choice = None
    for pair in PAIRS:
        b1 = (center[:, 0] + pair[0]) % 256
        b2 = (center[:, 0] + pair[1]) % 256
        ok = (~in_k64[np.arange(len(p)), b1]) & (~in_k64[np.arange(len(p)), b2])
        pair_max = np.maximum(kept_vals, np.maximum(p[np.arange(len(p)), b1], p[np.arange(len(p)), b2]))
        gap = pmax - np.where(ok, pair_max, base_max)
        hits = int((gap <= 3.0).sum())
        neg_loss = -float(gap.mean(dtype="d"))
        key = (hits, neg_loss)
        if best_key is None or key > best_key:
            best_key = key
            best_choice = (list(pair), hits, -neg_loss)
    return best_choice


def apply_single_beam(base, order, beam, slot, allow_inside_k64=False, post_warmup=True):
    out = base.copy()
    mask = np.arange(len(base)) % 187 >= 8 if post_warmup else np.ones(len(base), dtype=bool)
    if allow_inside_k64:
        mask &= ~(base == beam).any(1)
    else:
        mask &= ~(order == beam).any(1)
    out[mask, slot] = beam
    return out


def apply_pair_beams(base, order, b1, b2):
    out = base.copy()
    mask = (np.arange(len(base)) % 187 >= 8) & (~(order == b1).any(1)) & (~(order == b2).any(1))
    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]
    rows = np.flatnonzero(mask)
    out[rows, far[rows, 0]] = b1
    out[rows, far[rows, 1]] = b2
    return out


def apply_rel_single(base, order, rel, slot):
    out = base.copy()
    center = order[:, :1].astype(int)
    beam = (center[:, 0] + rel) % 256
    mask = (np.arange(len(base)) % 187 >= 8) & (~(order == beam[:, None]).any(1))
    out[mask, slot] = beam[mask]
    return out


def apply_rel_pair(base, order, pair):
    out = base.copy()
    center = order[:, :1].astype(int)
    b1 = (center[:, 0] + pair[0]) % 256
    b2 = (center[:, 0] + pair[1]) % 256
    mask = (np.arange(len(base)) % 187 >= 8) & (~(order == b1[:, None]).any(1)) & (~(order == b2[:, None]).any(1))
    far = np.argsort((base[:, :, None] == order[:, None, :]).argmax(2), axis=1)[:, -2:]
    rows = np.flatnonzero(mask)
    out[rows, far[rows, 0]] = b1[rows]
    out[rows, far[rows, 1]] = b2[rows]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    update_status(active_job="running_simple_controls_v1")
    cache = build_crossfit_cache()["outer"]
    val_bundle = load_val_bundle(verify_stage44=True)

    methods = [
        "gps_unchanged",
        "const_rescue_1",
        "const_rescue_1_any",
        "const_rescue_1_allwin",
        "const_rescue_2",
        "fixed_5_nogps",
        "fixed_rel_offset",
        "fixed_rel_pair",
    ]
    picks = {m: {} for m in methods}
    fold_hashes = {}

    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i != s]
        parts = [cache[tuple(k for k in ids if k != i)][i] for i in ids]
        p_tr = np.concatenate([pt["p"] for pt in parts])
        ord_tr = np.concatenate([pt["order"] for pt in parts])
        base_tr = np.concatenate([pt["base"] for pt in parts])

        c1_beam, c1_slot, c1_hits, _ = _fit_const_single(p_tr, ord_tr, base_tr, allow_inside_k64=False)
        c1a_beam, c1a_slot, c1a_hits, _ = _fit_const_single(p_tr, ord_tr, base_tr, allow_inside_k64=True)
        c2_b1, c2_b2, c2_hits, _ = _fit_const_pair(p_tr, ord_tr, base_tr)
        f5_list, f5_hits = _fit_fixed_5_nogps(p_tr)
        rel_off, rel_slot, rel_hits, _ = _fit_fixed_rel_offset(p_tr, ord_tr, base_tr)
        rp_pair, rp_hits, _ = _fit_fixed_rel_pair(p_tr, ord_tr, base_tr)

        vc = val_bundle[s]
        base_v, ord_v = vc["gps_base"], vc["order"]

        picks["gps_unchanged"][s] = base_v.copy()
        picks["const_rescue_1"][s] = apply_single_beam(base_v, ord_v, c1_beam, c1_slot, allow_inside_k64=False, post_warmup=True)
        picks["const_rescue_1_any"][s] = apply_single_beam(base_v, ord_v, c1a_beam, c1a_slot, allow_inside_k64=True, post_warmup=True)
        picks["const_rescue_1_allwin"][s] = apply_single_beam(base_v, ord_v, c1a_beam, c1a_slot, allow_inside_k64=True, post_warmup=False)
        picks["const_rescue_2"][s] = apply_pair_beams(base_v, ord_v, c2_b1, c2_b2)
        picks["fixed_5_nogps"][s] = np.tile(np.array(f5_list, dtype="uint8"), (len(base_v), 1))
        picks["fixed_rel_offset"][s] = apply_rel_single(base_v, ord_v, rel_off, rel_slot)
        picks["fixed_rel_pair"][s] = apply_rel_pair(base_v, ord_v, rp_pair)

        np.savez(OUT / f"choices{s}.npz", **{m: picks[m][s] for m in methods})
        meta = dict(
            train=ids,
            const_rescue_1=dict(beam=c1_beam, slot=c1_slot, train_hits=c1_hits),
            const_rescue_1_any=dict(beam=c1a_beam, slot=c1a_slot, train_hits=c1a_hits),
            const_rescue_2=dict(beams=[c2_b1, c2_b2], train_hits=c2_hits),
            fixed_5_nogps=dict(beams=f5_list, train_hits=f5_hits),
            fixed_rel_offset=dict(rel=rel_off, slot=rel_slot, train_hits=rel_hits),
            fixed_rel_pair=dict(pair=rp_pair, train_hits=rp_hits),
        )
        fpath = OUT / f"fold{s}.json"
        atomic_write_text(fpath, json.dumps(meta, indent=2) + "\n")
        fold_hashes[str(s)] = c.digest(fpath)
        print(f"Controls fold {s}: c1=({c1_beam},slot={c1_slot}), c2=({c2_b1},{c2_b2}), rel=({rel_off},slot={rel_slot}), f5={f5_list}", flush=True)

    atomic_write_text(OUT / "freeze.json", json.dumps(fold_hashes, indent=2) + "\n")

    summary_rows, block_frames = [], []
    for m in methods:
        enforce = m not in ("const_rescue_1_allwin", "fixed_5_nogps")
        ev = evaluate_single_picks(picks[m], val_bundle, enforce_warmup=enforce, seed_label=218, method_label=m)
        summary_rows.append(ev["summary"])
        block_frames.append(ev["blocks"])

    # Also append archived beyond64_v1 reference arms directly into comparison CSV for side-by-side comparison
    with np.load(ROOT / "results/beyond64_v1/choices36.npz") as _:
        pass
    from src.study_v2_common import load_primary_ref_picks
    ref_picks = load_primary_ref_picks()
    for arch_name in ("primary", "relative", "fixed"):
        ev = evaluate_single_picks(ref_picks[arch_name], val_bundle, enforce_warmup=True, seed_label=218, method_label=f"arch_{arch_name}")
        summary_rows.append(ev["summary"])
        block_frames.append(ev["blocks"])

    sdf = pd.DataFrame(summary_rows)
    bdf = pd.concat(block_frames, ignore_index=True)
    sdf.to_csv(OUT / "summary.csv", index=False)
    bdf.to_csv(OUT / "blocks.csv", index=False)

    cols = ["method", "s36", "s37", "s38", "s39", "macro", "delta_gps_pp", "delta_ref_pp", "loss_db", "loso_gps_omit39", "rescued", "gains", "losses", "one", "two"]
    readme = [
        "# Matched Simple Five-Probe Controls vs Archived Beyond-K64",
        "",
        "All controls fitted strictly on the 3 outer training scenarios without calibration/test access.",
        "",
        "```",
        sdf[cols].round(4).to_string(index=False),
        "```",
        "",
        "Key check: compare `const_rescue_1` vs `arch_fixed` and `fixed_rel_offset` vs `arch_relative` to isolate context-dependent switching value over constant training-selected actions.",
    ]
    atomic_write_text(OUT / "README.md", "\n".join(readme) + "\n")
    print("\n".join(readme))


if __name__ == "__main__":
    main()
