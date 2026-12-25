"""Fresh, precommitted simulation with unchanged analytical tracker and hybrid."""
import json
from pathlib import Path

import pandas as pd
import torch

from src.sim_3gpp_v2v_v9 import evaluate_condition

ROOT = Path(__file__).resolve().parents[1]
SEED = 91478261
N = 64
OUT = ROOT / "results/review_v10"


def main():
    cfg = json.loads((ROOT / "results/phase3_v9/sim_3gpp_choice.json").read_text())["selected_cfg"]
    frames = []
    for p in (0., 0.25):
        for sigma in (0.25, 0.75, 1.5, 2.5):
            print("Evaluating", SEED, p, sigma, "cuda", torch.cuda.is_available(), flush=True)
            d = evaluate_condition(sigma, p, cfg, n_drives=N, seed=SEED,
                                   use_gpu=torch.cuda.is_available())
            frames.append(d[d.group == "all"].assign(seed=SEED, drives=N))
    df = pd.concat(frames, ignore_index=True)
    assert df.n.eq(N * 173).all()
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "confirmation.csv", index=False)
    print(df.groupby("method").cov_pct.mean())


if __name__ == "__main__":
    main()
