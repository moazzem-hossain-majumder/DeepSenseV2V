"""Training-only structural ablation audit on DeepSense-V2V (46,720 training windows).

Evaluates the individual contribution of each structural design choice strictly on cross-fitted
training folds (zero test-set access):
  1. full_ac_bayes         - Full model (AC heading + empirical/Toeplitz kernel + gate + menu blend)
  2. no_menu_blend         - Disables w_gps >= 0.70 discrete-menu utility preservation
  3. no_innov_gate         - Disables RF-GPS circular innovation mismatch gating
  4. toeplitz_only_kernel  - Pure shift-invariant Toeplitz kernel (m_prior=1e9, no per-beam counts)
  5. hard_3ms_heading      - Replaces smooth AC heading with hard 3 m / 3 m/s conditional hold
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import selection_v5 as v
from src.feedback_v8 import CACHE as V8_CACHE, SC, load as load_v8
from src.imm_bayes_v9 import (
    LAGS,
    OUT,
    build_geometric_gps_prior,
    build_gps_prior,
    compute_imm_features,
    fit_beam_kernel,
    imm_bayes_track,
    load_imm_scenario,
)
from src.replay_v8 import metrics, summarize
from src.review_replay import deficit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((OUT / "choice.json").read_text())["selected_cfg"]
    train_data = {s: load_imm_scenario(s, "train") for s in SC}
    train_v8 = {s: load_v8(s, "train") for s in SC}
    regs = {s: joblib.load(v.CACHE / f"k64_s{s}.joblib") for s in SC}
    defaults = {s: joblib.load(V8_CACHE / f"fold{s}.joblib")[0] for s in SC}

    kernels_full = {
        s: fit_beam_kernel([train_data[i]["power"] for i in SC if i != s], w_u=0.5, m_prior=20.0)
        for s in SC
    }
    kernels_toep = {
        s: fit_beam_kernel([train_data[i]["power"] for i in SC if i != s], w_u=0.5, m_prior=1e9)
        for s in SC
    }

    rows = []
    for s in SC:
        d = train_data[s]
        p = d["power"]
        reg = regs[s]
        default = defaults[s]
        _, _, m_full = kernels_full[s]
        _, _, m_toep = kernels_toep[s]

        _, kappa, _, dist_imm = compute_imm_features(
            d, sigma_gps=cfg["sigma_gps"], v_0=cfg["v_0"], v_scale=0.35
        )
        menu_imm, b_gps, sigma_beam = build_gps_prior(d, dist_imm, kappa, reg)

        # Hard 3 m / 3 m/s conditional hold prior for ablation 5
        dist_hard = train_v8[s]["other"][:, 1].astype(np.float64)
        kappa_hard = np.where(d["speed"] < 3.0, 6.0, 20.0)
        menu_hard, b_hard, sig_hard = build_gps_prior(d, dist_hard, kappa_hard, reg)

        # Zero-tree analytical geometric prior for complexity/footprint ablation
        b_geom, sig_geom = build_geometric_gps_prior(d, dist_imm, kappa)

        groups = [
            ("all", np.ones(len(p), dtype=bool)),
            ("slow", d["speed"] < 0.5),
            ("mid", (d["speed"] >= 0.5) & (d["speed"] < 3.0)),
            ("moving", d["speed"] >= 3.0),
            ("crossing", d["change"]),
        ]

        variants = {}
        for lag in LAGS:
            variants[f"full_ac_bayes_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_full, b_gps, sigma_beam, menu_imm=menu_imm,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=True,
            )
            variants[f"no_menu_blend_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_full, b_gps, sigma_beam, menu_imm=None,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=True,
            )
            variants[f"zero_tree_geom_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_full, b_geom, sig_geom, menu_imm=None,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=True,
            )
            variants[f"no_innov_gate_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_full, b_gps, sigma_beam, menu_imm=menu_imm,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=False,
            )
            variants[f"exact_bayes_resp_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_full, b_gps, sigma_beam, menu_imm=menu_imm,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=True, gate_mode="bayes_resp",
            )
            variants[f"toeplitz_only_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_toep, b_gps, sigma_beam, menu_imm=menu_imm,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=True,
            )
            variants[f"hard_3ms_heading_L{lag}"], _ = imm_bayes_track(
                d, lag, default, m_full, b_hard, sig_hard, menu_imm=menu_hard,
                c_lag=cfg["c_lag"], beta_gps=cfg["beta_gps"], k=5, use_gate=True,
            )

        for mname, ids in variants.items():
            gap = deficit(p, ids)
            for grp_name, mask_grp in groups:
                for block in np.unique(d["b"][mask_grp]):
                    mask = mask_grp & (d["b"] == block)
                    rows.append(
                        dict(
                            s=s,
                            block=block,
                            group=grp_name,
                            method=mname,
                            seed=0,
                            n=int(mask.sum()),
                            **metrics(gap[mask]),
                        )
                    )

    raw_df = pd.DataFrame(rows)
    _, avg = summarize(raw_df)
    avg_reset = avg.reset_index()
    # Parse variant base name and lag cleanly
    avg_reset["lag"] = avg_reset["method"].str.extract(r"_L(\d+)$").astype(int)
    avg_reset["variant"] = avg_reset["method"].str.replace(r"_L\d+$", "", regex=True)
    out = avg_reset[avg_reset["group"].isin(["all", "crossing"])][
        ["variant", "lag", "group", "hit", "loss", "severe", "score"]
    ].sort_values(["lag", "group", "score"], ascending=[True, True, False])
    out.to_csv(OUT / "ablation_train.csv", index=False)

    print("\n=== Training-Only Structural Ablation (46,720 windows) ===")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
