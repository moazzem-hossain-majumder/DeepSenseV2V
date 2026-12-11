"""Shared evaluation and strict 3-part champion-stop logic for Study V4."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.beyond64 import c
from src.study_v2_common import (
    ROOT,
    SEEDS,
    atomic_write_text,
    load_primary_ref_picks,
    verify_five_beam_invariants,
)

V4_ROOT = ROOT / "results/study_v4"
PROTOCOL_V4 = ROOT / "paper/STUDY_V4_POWER_CAP3.md"
F14_OUT = ROOT / "results/study_v3/f14_power_aware_f11"


def load_f14_picks() -> dict:
    return {
        sd: {s: np.load(F14_OUT / f"choices{s}_seed{sd}.npz")["primary"] for s in c.SCENARIOS}
        for sd in SEEDS
    }


def _collect_boot_metrics(seed_map: dict, val_bundle: dict, enforce_warmup: bool = True):
    seed_rows = []
    boot_3db, boot_1db, boot_apl = [], [], []

    for sd, picks in seed_map.items():
        rng = np.random.default_rng(218)
        s_3, s_1, s_apl = [], [], []
        scen_stats = []
        tot_one = tot_two = tot_resc = tot_gains = tot_losses = tot_fb = 0
        for s in c.SCENARIOS:
            vc = val_bundle[s]
            p, b, order, gps = vc["p"], vc["blocks"], vc["order"], vc["gps_base"]
            ids = picks[s].astype("uint8")
            verify_five_beam_invariants(ids, gps_base=gps, enforce_warmup=enforce_warmup)

            row_ix = np.arange(len(p))[:, None]
            pmax = p.max(1)
            argmax = p.argmax(1)
            gap = pmax - p[row_ix, ids].max(1)
            gap_gps = pmax - p[row_ix, gps].max(1)
            hit1 = gap <= 1.0
            hit3 = gap <= 3.0
            hit_gps = gap_gps <= 3.0
            sev = gap > 10.0
            excluded = (pmax - np.take_along_axis(p, order, 1).max(1)) > 3.0
            chg = (ids != gps).sum(1)

            tot_one += int((chg == 1).sum())
            tot_two += int((chg == 2).sum())
            tot_fb += int(np.all(ids == gps, axis=1).sum())
            tot_resc += int((excluded & hit3).sum())
            tot_gains += int((hit3 & ~hit_gps).sum())
            tot_losses += int((~hit3 & hit_gps).sum())

            scen_stats.append(dict(
                s=s,
                n=len(p),
                top1=100.0 * float((ids[:, 0] == argmax).mean()),
                top5_exact=100.0 * float(np.any(ids == argmax[:, None], axis=1).mean()),
                hit_1db=100.0 * float(hit1.mean()),
                hit_3db=100.0 * float(hit3.mean()),
                apl_db=float(gap.mean(dtype="d")),
                sev_10db=100.0 * float(sev.mean()),
            ))

            blocks, n_blk = np.unique(b, return_counts=True)
            draws = rng.integers(len(n_blk), size=(4000, len(n_blk)))
            c3 = np.array([int(hit3[b == blk].sum()) for blk in blocks])
            c1 = np.array([int(hit1[b == blk].sum()) for blk in blocks])
            sg = np.array([float(gap[b == blk].sum(dtype="d")) for blk in blocks])
            den = n_blk[draws].sum(1)
            s_3.append(100.0 * c3[draws].sum(1) / den)
            s_1.append(100.0 * c1[draws].sum(1) / den)
            s_apl.append(sg[draws].sum(1) / den)

        sdf = pd.DataFrame(scen_stats).set_index("s")
        m = sdf[["top1", "top5_exact", "hit_1db", "hit_3db", "apl_db", "sev_10db"]].mean().to_dict()
        m.update(
            seed=int(sd),
            s36=float(sdf.loc[36, "hit_3db"]),
            s37=float(sdf.loc[37, "hit_3db"]),
            s38=float(sdf.loc[38, "hit_3db"]),
            s39=float(sdf.loc[39, "hit_3db"]),
            apl36=float(sdf.loc[36, "apl_db"]),
            apl37=float(sdf.loc[37, "apl_db"]),
            apl38=float(sdf.loc[38, "apl_db"]),
            apl39=float(sdf.loc[39, "apl_db"]),
            omit39_3db=float(sdf.loc[[36, 37, 38], "hit_3db"].mean()),
            omit39_apl_db=float(sdf.loc[[36, 37, 38], "apl_db"].mean()),
            fallback_pct=100.0 * float(tot_fb) / float(sdf["n"].sum()),
            one=tot_one,
            two=tot_two,
            rescued=tot_resc,
            gains=tot_gains,
            losses=tot_losses,
        )
        seed_rows.append(m)
        boot_3db.append(np.mean(s_3, axis=0))
        boot_1db.append(np.mean(s_1, axis=0))
        boot_apl.append(np.mean(s_apl, axis=0))

    seed_df = pd.DataFrame(seed_rows)
    return seed_df, np.mean(boot_3db, axis=0), np.mean(boot_1db, axis=0), np.mean(boot_apl, axis=0)


def evaluate_against_champion(picks_by_seed: dict, val_bundle: dict,
                              champ_picks_by_seed: dict, champ_name: str,
                              method_label: str,
                              r0_picks_by_s: dict | None = None) -> dict:
    """Evaluate 3-seed predictions against standing champion C, R0 (beyond64_primary), and GPS."""
    gps_map = {218: {s: val_bundle[s]["gps_base"] for s in c.SCENARIOS}}
    r0_map = {218: (load_primary_ref_picks()["primary"] if r0_picks_by_s is None else r0_picks_by_s)}

    m_df, m_3, m_1, m_apl = _collect_boot_metrics(picks_by_seed, val_bundle, enforce_warmup=True)
    c_df, c_3, c_1, c_apl = _collect_boot_metrics(champ_picks_by_seed, val_bundle, enforce_warmup=True)
    g_df, g_3, g_1, g_apl = _collect_boot_metrics(gps_map, val_bundle, enforce_warmup=False)
    r0_df, _, _, _ = _collect_boot_metrics(r0_map, val_bundle, enforce_warmup=True)

    m_mean = m_df.mean(numeric_only=True).to_dict()
    c_mean = c_df.mean(numeric_only=True).to_dict()
    g_mean = g_df.mean(numeric_only=True).to_dict()
    r0_mean = r0_df.mean(numeric_only=True).to_dict()

    ci_apl_c = np.percentile(m_apl - c_apl, [2.5, 97.5])
    ci_d3_c = np.percentile(m_3 - c_3, [2.5, 97.5])
    ci_d1_c = np.percentile(m_1 - c_1, [2.5, 97.5])
    ci_apl_g = np.percentile(m_apl - g_apl, [2.5, 97.5])
    ci_d3_g = np.percentile(m_3 - g_3, [2.5, 97.5])

    loso_gps = {omit: float(np.mean([m_mean[f"s{k}"] for k in c.SCENARIOS if k != omit]) -
                            np.mean([g_mean[f"s{k}"] for k in c.SCENARIOS if k != omit]))
                for omit in c.SCENARIOS}
    loso_r0 = {omit: float(np.mean([m_mean[f"s{k}"] for k in c.SCENARIOS if k != omit]) -
                           np.mean([r0_mean[f"s{k}"] for k in c.SCENARIOS if k != omit]))
               for omit in c.SCENARIOS}

    d_apl_c = float(m_mean["apl_db"] - c_mean["apl_db"])
    d_3_c = float(m_mean["hit_3db"] - c_mean["hit_3db"])
    d_1_c = float(m_mean["hit_1db"] - c_mean["hit_1db"])
    loso_gps_min = float(min(loso_gps.values()))
    loso_r0_min = float(min(loso_r0.values()))

    power_cond = (d_apl_c <= -0.08) and (d_3_c >= -0.01) and (ci_apl_c[1] < 0.0)
    acc_cond = (d_3_c >= 0.20) and (d_apl_c <= 0.01) and (ci_d3_c[0] > 0.0)
    loso_cond = (loso_gps_min > 0.0) and (loso_r0_min > 0.0) and (m_mean["omit39_apl_db"] <= c_mean["omit39_apl_db"] + 0.02)

    win = bool((power_cond or acc_cond) and loso_cond)
    reasons = []
    if not (power_cond or acc_cond):
        reasons.append(
            f"bar_missed(d_apl_C={d_apl_c:+.4f} CI[{ci_apl_c[0]:+.4f},{ci_apl_c[1]:+.4f}], "
            f"d_3db_C={d_3_c:+.4f} CI[{ci_d3_c[0]:+.4f},{ci_d3_c[1]:+.4f}])"
        )
    if not loso_cond:
        reasons.append(
            f"loso_missed(loso_gps_min={loso_gps_min:+.4f}, loso_r0_min={loso_r0_min:+.4f}, "
            f"omit39_apl={m_mean['omit39_apl_db']:.4f} vs C={c_mean['omit39_apl_db']:.4f})"
        )

    summary = dict(
        method=method_label,
        champion_compared=champ_name,
        top1=m_mean["top1"],
        top5_exact=m_mean["top5_exact"],
        hit_1db=m_mean["hit_1db"],
        hit_3db=m_mean["hit_3db"],
        hit_3db_std=float(m_df["hit_3db"].std(ddof=1)) if len(m_df) > 1 else 0.0,
        apl_db=m_mean["apl_db"],
        apl_std=float(m_df["apl_db"].std(ddof=1)) if len(m_df) > 1 else 0.0,
        sev_10db=m_mean["sev_10db"],
        s36=m_mean["s36"], s37=m_mean["s37"], s38=m_mean["s38"], s39=m_mean["s39"],
        apl36=m_mean["apl36"], apl37=m_mean["apl37"], apl38=m_mean["apl38"], apl39=m_mean["apl39"],
        omit39_3db=m_mean["omit39_3db"],
        omit39_apl_db=m_mean["omit39_apl_db"],
        fallback_pct=m_mean["fallback_pct"],
        one=m_mean["one"], two=m_mean["two"],
        rescued=m_mean["rescued"], gains=m_mean["gains"], losses=m_mean["losses"],
        delta_3db_vs_gps=m_mean["hit_3db"] - g_mean["hit_3db"],
        d3_gps_lo=float(ci_d3_g[0]), d3_gps_hi=float(ci_d3_g[1]),
        delta_apl_vs_gps=m_mean["apl_db"] - g_mean["apl_db"],
        apl_gps_lo=float(ci_apl_g[0]), apl_gps_hi=float(ci_apl_g[1]),
        delta_3db_vs_C=d_3_c,
        d3_C_lo=float(ci_d3_c[0]), d3_C_hi=float(ci_d3_c[1]),
        delta_1db_vs_C=d_1_c,
        d1_C_lo=float(ci_d1_c[0]), d1_C_hi=float(ci_d1_c[1]),
        delta_apl_vs_C=d_apl_c,
        apl_C_lo=float(ci_apl_c[0]), apl_C_hi=float(ci_apl_c[1]),
        loso_gps_min=loso_gps_min,
        loso_r0_min=loso_r0_min,
        v4_win=win,
        v4_reasons="WIN" if win else "; ".join(reasons),
    )
    return dict(summary=summary, seed_df=m_df)
