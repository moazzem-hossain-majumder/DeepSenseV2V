"""Mandatory audit of codebook indexing, panel wrapping, power distributions, beam 32/33 concentration, and archived beyond64_v1 replay."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src import beyond64 as b64
from src.beyond64 import c, tr, REL, PAIRS, generate as generate_b64
from src.beam_reconstruction import N_ARR, N_BEAMS_PER_ARR, N_BEAMS_TOTAL
from src.study_v2_common import (
    ROOT,
    GPS_REF_MACRO,
    atomic_write_text,
    load_val_bundle,
    verify_isolated_shards,
    verify_five_beam_invariants,
    update_status,
)

OUT = ROOT / "results/audit_beyond64_v1"


def audit_power_and_profiles(val_bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    profile_stats = {}
    beam_rows = []
    target_beams = sorted(set(list(range(24, 42)) + [96, 97, 160, 161, 224, 225]))

    for split in ("train", "val"):
        split_summary = {}
        for s in c.SCENARIOS:
            if split == "val":
                vc = val_bundle[s]
                d, p, b = vc["d"], vc["p"], vc["blocks"]
                order = vc["order"]
            else:
                _, d, p, b, _ = c.data(s, "train")
                _, _, offset, _ = c.prepare([i for i in c.SCENARIOS if i != s])
                order = c.ranking(d, offset)

            pmax = p.max(1)
            argmax = p.argmax(1)
            ties = (p == pmax[:, None]).sum(1) > 1
            clipped = np.isclose(p, -120.0, atol=1e-4).sum()
            # Sequence-preserving continuity check (every 187 windows = 1 sequence)
            p_seq = p.reshape(-1, 187, 256)
            argmax_seq = argmax.reshape(-1, 187)
            dup_adj = np.all(np.isclose(p_seq[:, 1:], p_seq[:, :-1], atol=1e-5), axis=2)
            mean_step_abs_db = float(np.abs(p_seq[:, 1:] - p_seq[:, :-1]).mean())
            step_argmax_changed = float((argmax_seq[:, 1:] != argmax_seq[:, :-1]).mean())

            useful = (pmax[:, None] - p) <= 3.0
            k64_excluded = ~(np.take_along_axis(useful, order, 1).any(1))

            split_summary[str(s)] = dict(
                n=int(len(p)),
                n_seq=int(len(p) // 187),
                min_db=float(p.min()),
                max_db=float(p.max()),
                nonfinite=int((~np.isfinite(p)).sum()),
                clipped_entries=int(clipped),
                tie_windows=int(ties.sum()),
                adjacent_duplicate_windows=int(dup_adj.sum()),
                mean_frame_delta_db=mean_step_abs_db,
                argmax_change_rate=step_argmax_changed,
                k64_excluded_count=int(k64_excluded.sum()),
                k64_excluded_pct=float(100.0 * k64_excluded.mean()),
            )

            # Per-beam stats for beam 32/33 vs nearby and panel centers
            gap = pmax[:, None] - p
            for bm in target_beams:
                g_bm = gap[:, bm]
                p_bm = p[:, bm]
                u_bm = useful[:, bm]
                beam_rows.append(dict(
                    split=split,
                    scenario=int(s),
                    beam=int(bm),
                    panel=int(bm // 64),
                    pos_in_panel=int(bm % 64),
                    mean_db=float(p_bm.mean()),
                    median_db=float(np.median(p_bm)),
                    p90_db=float(np.percentile(p_bm, 90)),
                    mean_gap_db=float(g_bm.mean()),
                    within_3db_pct=float(100.0 * u_bm.mean()),
                    argmax_pct=float(100.0 * (argmax == bm).mean()),
                    excl_rescue_count=int((k64_excluded & u_bm).sum()),
                    excl_rescue_pct_of_excl=float(100.0 * (k64_excluded & u_bm).sum() / max(1, k64_excluded.sum())),
                ))
        profile_stats[split] = split_summary

    # Validation per-block exclusion & panel breakdown + beam 32/33
    block_panel_rows = []
    for s in c.SCENARIOS:
        vc = val_bundle[s]
        p, b, order = vc["p"], vc["blocks"], vc["order"]
        pmax = p.max(1)
        argmax = p.argmax(1)
        useful = (pmax[:, None] - p) <= 3.0
        k64_excl = ~(np.take_along_axis(useful, order, 1).any(1))
        for blk in np.unique(b):
            m = b == blk
            argmax_panel = argmax[m] // 64
            panel_shares = {f"argmax_p{k}_pct": float(100.0 * (argmax_panel == k).mean()) for k in range(4)}
            block_panel_rows.append(dict(
                scenario=int(s),
                block=int(blk),
                n=int(m.sum()),
                k64_excl=int(k64_excl[m].sum()),
                k64_excl_pct=float(100.0 * k64_excl[m].mean()),
                beam32_excl_rescue=int((m & k64_excl & useful[:, 32]).sum()),
                beam33_excl_rescue=int((m & k64_excl & useful[:, 33]).sum()),
                beam32_argmax=int((m & (argmax == 32)).sum()),
                beam33_argmax=int((m & (argmax == 33)).sum()),
                **panel_shares,
            ))

    return pd.DataFrame(beam_rows), pd.DataFrame(block_panel_rows), profile_stats


def audit_wrapping_and_concentration(val_bundle: dict) -> tuple[pd.DataFrame, dict]:
    wrap_stats = {}
    total_single_checks = 0
    wrap_255_0_count = 0
    cross_panel_count = 0

    for s in c.SCENARIOS:
        vc = val_bundle[s]
        center = vc["order"][:, :1].astype(int)
        for r in REL:
            raw_idx = center[:, 0] + r
            wrapped = (raw_idx < 0) | (raw_idx >= 256)
            target = raw_idx % 256
            cross_panel = (target // 64) != (center[:, 0] // 64)
            total_single_checks += len(center)
            wrap_255_0_count += int(wrapped.sum())
            cross_panel_count += int(cross_panel.sum())

    wrap_stats = dict(
        n_arr=N_ARR,
        n_beams_per_arr=N_BEAMS_PER_ARR,
        n_beams_total=N_BEAMS_TOTAL,
        total_relative_candidate_evals=total_single_checks,
        modulo_256_wrap_count=wrap_255_0_count,
        modulo_256_wrap_pct=float(100.0 * wrap_255_0_count / total_single_checks),
        cross_panel_jump_count=cross_panel_count,
        cross_panel_jump_pct=float(100.0 * cross_panel_count / total_single_checks),
    )

    # Archived beyond64_v1 replay, isolation & concentration audit
    freeze = json.loads((b64.OUT / "freeze.json").read_text(encoding="utf-8"))
    assert freeze["files"] == b64.sources(), "beyond64_v1 source mismatch"
    arms = ["gps", "primary", "relative", "fixed", "single", "double", "zero", "strict"]
    arm_picks = {a: {} for a in arms}
    for s in c.SCENARIOS:
        fpath = b64.OUT / f"fold{s}.json"
        assert c.digest(fpath) == freeze["folds"][str(s)]
        fmeta = json.loads(fpath.read_text(encoding="utf-8"))
        assert fmeta["train"] == [i for i in c.SCENARIOS if i != s]
        assert c.digest(fpath.with_suffix(".joblib")) == fmeta["sha256"]
        with np.load(b64.OUT / f"choices{s}.npz") as arch:
            for a in arms:
                ids = arch[a].astype("uint8")
                verify_five_beam_invariants(ids, gps_base=val_bundle[s]["gps_base"], enforce_warmup=True)
                arm_picks[a][s] = ids

    # Check exact GPS replay against GPS_REF_MACRO
    gps_rates = []
    for s in c.SCENARIOS:
        p = val_bundle[s]["p"]
        ids = arm_picks["gps"][s]
        gap = p.max(1) - np.take_along_axis(p, ids, 1).max(1)
        gps_rates.append(100.0 * (gap <= 3.0).mean())
    assert abs(np.mean(gps_rates) - GPS_REF_MACRO) < 1e-10

    conc_rows = []
    for a in arms:
        if a == "gps":
            continue
        tot_gains = 0
        tot_losses = 0
        beam_gain_counts = np.zeros(256, dtype=int)
        block_gain_counts = {}
        scen_rates = {}
        scen_no32_33 = {}
        for s in c.SCENARIOS:
            vc = val_bundle[s]
            p, b = vc["p"], vc["blocks"]
            row_ix = np.arange(len(p))[:, None]
            gps_hit = (p.max(1) - p[row_ix, arm_picks["gps"][s]].max(1)) <= 3.0
            arm_vals = p[row_ix, arm_picks[a][s]]
            arm_hit = (p.max(1) - arm_vals.max(1)) <= 3.0
            best_in_set = arm_picks[a][s][np.arange(len(p)), arm_vals.argmax(1)]
            gains = arm_hit & ~gps_hit
            losses = ~arm_hit & gps_hit
            tot_gains += int(gains.sum())
            tot_losses += int(losses.sum())
            beam_gain_counts += np.bincount(best_in_set[gains], minlength=256)
            for blk in np.unique(b):
                block_gain_counts[f"{s}:{int(blk)}"] = int((gains & (b == blk)).sum())
            scen_rates[s] = float(100.0 * arm_hit.mean())
            # Post-hoc sensitivity: what if gains involving best_in_set in {32, 33} were reverted?
            drop3233 = gains & np.isin(best_in_set, [32, 33])
            scen_no32_33[s] = float(100.0 * (arm_hit & ~drop3233).mean())

        top_bm = int(beam_gain_counts.argmax())
        top_bm_cnt = int(beam_gain_counts[top_bm])
        cnt_32_33 = int(beam_gain_counts[32] + beam_gain_counts[33])
        top_blk = max(block_gain_counts, key=block_gain_counts.get)
        top_blk_cnt = int(block_gain_counts[top_blk])
        cnt_38_14_39_8 = int(block_gain_counts.get("38:14", 0) + block_gain_counts.get("39:8", 0))

        macro = float(np.mean(list(scen_rates.values())))
        gps_m = float(np.mean(gps_rates))
        omit39_delta = float(np.mean([scen_rates[k] for k in (36, 37, 38)]) - np.mean(gps_rates[:3]))
        no3233_macro = float(np.mean(list(scen_no32_33.values())))

        conc_rows.append(dict(
            arm=a,
            macro_pct=macro,
            delta_gps_pp=macro - gps_m,
            gains=tot_gains,
            losses=tot_losses,
            top_gain_beam=top_bm,
            top_beam_gains=top_bm_cnt,
            top_beam_share_pct=float(100.0 * top_bm_cnt / max(1, tot_gains)),
            beam32_33_gains=cnt_32_33,
            beam32_33_share_pct=float(100.0 * cnt_32_33 / max(1, tot_gains)),
            top_gain_block=top_blk,
            top_block_gains=top_blk_cnt,
            blocks_38_14_39_8_gains=cnt_38_14_39_8,
            blocks_38_14_39_8_share_pct=float(100.0 * cnt_38_14_39_8 / max(1, tot_gains)),
            posthoc_omit39_delta_pp=omit39_delta,
            posthoc_drop_beam32_33_delta_pp=no3233_macro - gps_m,
        ))

    return pd.DataFrame(conc_rows), wrap_stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    update_status(active_job="running_mandatory_audit_beyond64")
    verify_isolated_shards()
    val_bundle = load_val_bundle(verify_stage44=True)

    beam_df, panel_df, profile_stats = audit_power_and_profiles(val_bundle)
    conc_df, wrap_stats = audit_wrapping_and_concentration(val_bundle)

    beam_df.to_csv(OUT / "beam_stats.csv", index=False)
    panel_df.to_csv(OUT / "panel_stats.csv", index=False)
    conc_df.to_csv(OUT / "concentration.csv", index=False)

    integrity = dict(
        verified_shards=verify_isolated_shards(),
        beyond64_freeze_verified=True,
        stage44_profiles_exact_match=True,
        gps_replay_macro_pct=GPS_REF_MACRO,
        wrapping=wrap_stats,
        profile_quality=profile_stats,
    )
    atomic_write_text(OUT / "integrity.json", json.dumps(integrity, indent=2) + "\n")

    # Summary comparison for beams 32/33 vs neighbors across scenarios
    val_beams = beam_df[beam_df["split"] == "val"].copy()
    val_beams["group"] = np.where(
        val_beams["beam"].isin([32, 33]),
        "beam_32_33",
        np.where(val_beams["beam"].isin(list(range(24, 30)) + list(range(36, 42))), "neighbors_24_41", "other_centers"),
    )
    grp_tbl = val_beams.groupby(["scenario", "group"])[["mean_db", "within_3db_pct", "argmax_pct", "excl_rescue_count"]].mean()

    lines = [
        "# Mandatory Audit: Codebook, Wrapping, Power Quality, and Beam 32/33 Concentration",
        "",
        "Generated strictly on `isolated_v1` shards and archived `beyond64_v1` predictions (zero calibration/test reads).",
        "",
        "## 1. Integrity & Codebook Semantics Verification",
        f"- **Isolated shards SHA-256 & Stage 44 profiles:** Exact match across Scenarios 36–39 (`gps` replay = `{GPS_REF_MACRO:.5f}%`).",
        f"- **Codebook layout (`src/beam_reconstruction.py`):** 4 subarrays × 64 beams = 256 zero-based indices (`pwr1`: 0–63, `pwr2`: 64–127, `pwr3`: 128–191, `pwr4`: 192–255). Indices are codebook ordering IDs, **not** calibrated physical azimuth angles; cross-panel continuity is not physically guaranteed.",
        f"- **Circular boundary wrapping (`beyond64.py`):** Across `{wrap_stats['total_relative_candidate_evals']}` single-beam relative candidate checks (`REL`), `{wrap_stats['modulo_256_wrap_count']}` (`{wrap_stats['modulo_256_wrap_pct']:.2f}%`) wrap across `255 <-> 0` and `{wrap_stats['cross_panel_jump_count']}` (`{wrap_stats['cross_panel_jump_pct']:.2f}%`) jump across 64-beam array boundaries.",
        "",
        "## 2. Power Profile Quality (Validation)",
        "```",
        pd.DataFrame.from_dict(profile_stats["val"], orient="index").to_string(),
        "```",
        "",
        "## 3. Beam 32/33 vs Neighbor Indices (Validation)",
        "```",
        grp_tbl.round(3).to_string(),
        "```",
        "",
        "## 4. K64 Exclusions & Dominant Blocks (Validation)",
        "```",
        panel_df.round(2).to_string(index=False),
        "```",
        "",
        "## 5. Archived `beyond64_v1` Concentration & Post-Hoc Sensitivity",
        "Note: Omitting beam `{32, 33}` or Scenario 39 below is strictly a post-hoc diagnostic check.",
        "```",
        conc_df.round(4).to_string(index=False),
        "```",
        "",
    ]
    atomic_write_text(OUT / "README.md", "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
