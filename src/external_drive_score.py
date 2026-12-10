"""Offline scorer for separately supplied, prospectively registered external outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.paired_geometry import ROOT, SEEDS, outcomes


def score(folder):
    plan = json.loads((folder / "registration.json").read_text())
    drives = plan["drives"]
    if not drives or len({d["route"] for d in drives}) != len(drives):
        raise ValueError("Register one independent drive per route")
    if len({d["id"] for d in drives}) != len(drives):
        raise ValueError("Duplicate drive")
    checks = pd.read_csv(ROOT / "results/statistical_audit/checkpoint_checks.csv").set_index("stage")
    results = []
    for drive in drives:
        if not all(drive.get(k) for k in ("route", "id", "date", "location", "blocks",
                                          "clock_evidence", "codebook_evidence", "preprocessing_sha256")):
            raise ValueError("Missing provenance")
        with np.load(folder / (drive["id"] + ".npz"), allow_pickle=False) as data:
            ids, power = data["ids"], data["profiles"]
            if not len(ids) or len(np.unique(ids)) != len(ids) or power.shape != (len(ids), 256):
                raise ValueError("Invalid window identity or codebook")
            if not np.isfinite(power).all() or not ((power == power.max(1, keepdims=True)).sum(1) == 1).all():
                raise ValueError("Invalid power profile or tied maximum")
            if data["blocks"].shape != ids.shape or set(data["blocks"]) != set(drive["blocks"]):
                raise ValueError("Block registration mismatch")
            effects = []
            for i, seed in enumerate(SEEDS):
                arms = []
                for offset in (0, 1):
                    stage = f"stage{269 + 10*i + offset}"
                    if data[stage + "_sha256"].item() != checks.loc[stage, "sha256"]:
                        raise ValueError("Checkpoint mismatch")
                    np.testing.assert_array_equal(data[stage + "_ids"], ids)
                    arms.append(outcomes(data[stage], power))
                effects.append({k: arms[1][k].mean() - arms[0][k].mean()
                                for k in ("alternative", "success", "hit", "loss_db")})
            results.append(dict(drive=drive["id"], **pd.DataFrame(effects).mean().to_dict()))
    frame = pd.DataFrame(results)
    print(frame.to_string(index=False))
    if len(frame) > 1:
        values = frame.alternative.to_numpy()
        draws = np.random.default_rng(218).choice(values, (4000, len(values))).mean(1)
        print("Alternative-only RGB minus GPS (pp), mean and drive interval:",
              100*values.mean(), 100*np.quantile(draws, [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    score(parser.parse_args().folder)
