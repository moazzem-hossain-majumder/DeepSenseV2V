"""Frozen Independent 96-Drive 3GPP TR 37.885 Confirmatory Evaluation.

Executes a single-shot evaluation on brand-new seeds (20271201, 20271202, 20271203;
32 drives per seed x 8 conditions = 768 drive-condition realizations) using strictly
locked tracker code and hyperparameters from results/phase3_v9/sim_3gpp_choice.json.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.sim_3gpp_v2v_v9 import OUT, evaluate_condition

ROOT = Path(__file__).resolve().parents[1]
CONFIRM_SEEDS = (20271201, 20271202, 20271203)
N_DRIVES_PER_SEED = 32


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    choice_path = OUT / "sim_3gpp_choice.json"
    choice = json.loads(choice_path.read_text())
    tuned_cfg = choice["selected_cfg"]

    manifest = {
        "purpose": "Single-shot frozen confirmatory synthetic benchmark (untouched seeds)",
        "confirm_seeds": list(CONFIRM_SEEDS),
        "n_drives_per_seed": N_DRIVES_PER_SEED,
        "total_drives": len(CONFIRM_SEEDS) * N_DRIVES_PER_SEED,
        "frozen_sha256": {
            "src/imm_bayes_v9.py": _sha256(ROOT / "src" / "imm_bayes_v9.py"),
            "src/sim_3gpp_v2v_v9.py": _sha256(ROOT / "src" / "sim_3gpp_v2v_v9.py"),
            "results/phase3_v9/sim_3gpp_choice.json": _sha256(choice_path),
        },
        "selected_cfg": tuned_cfg,
    }

    frames = []
    for seed in CONFIRM_SEEDS:
        for p_blk in (0.0, 0.25):
            for sigma_p in (0.25, 0.75, 1.5, 2.5):
                df = evaluate_condition(
                    sigma_p, p_blk, tuned_cfg, n_drives=N_DRIVES_PER_SEED, seed=seed
                )
                sub = df[df["group"] == "all"].copy()
                sub["confirm_seed"] = int(seed)
                frames.append(sub)
        print(f"Confirmation seed {seed} ({N_DRIVES_PER_SEED} drives x 8 conditions) done.", flush=True)

    raw_df = pd.concat(frames, ignore_index=True)
    summary_df = (
        raw_df.groupby(["sigma_p", "p_blk", "method"], as_index=False)[
            ["cov_pct", "loss_db", "severe_pct", "score", "outage_pct", "eta_bps_hz", "mean_k"]
        ]
        .mean()
        .sort_values(["p_blk", "sigma_p", "cov_pct"], ascending=[True, True, False])
    )
    summary_df["n_drives"] = len(CONFIRM_SEEDS) * N_DRIVES_PER_SEED

    summary_df.to_csv(OUT / "frozen_confirmation_3gpp.csv", index=False)
    (OUT / "frozen_confirmation_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Print aggregate headline summary across all 8 conditions
    agg = (
        summary_df.groupby("method", as_index=False)[
            ["cov_pct", "loss_db", "severe_pct", "outage_pct", "eta_bps_hz", "mean_k"]
        ]
        .mean()
        .sort_values("cov_pct", ascending=False)
    )
    print("\n=== Frozen 96-Drive 3GPP Confirmation (8-Condition Mean, Seeds 20271201-20271203) ===")
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
