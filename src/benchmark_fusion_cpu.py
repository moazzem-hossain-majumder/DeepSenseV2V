"""Time one cached-feature forward pass on a fixed CPU thread budget."""
import hashlib
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from src.paired_geometry import ROOT
from src.swin_comparison_training import Fusion


@torch.inference_mode()
def benchmark():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    gps = torch.zeros(1, 5, 9)
    rgb = torch.zeros(1, 5, 8, 280)
    checks = pd.read_csv(ROOT / "results/statistical_audit/checkpoint_checks.csv")
    rows = []
    for stage, vision in [("stage269", False), ("stage270", True)]:
        path = ROOT / "results/swin_comparison_v1" / stage / "best.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == checks.loc[checks.stage == stage, "sha256"].item()
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["config"]["vision"] == vision
        model = Fusion(vision).eval()
        model.load_state_dict(state["model"])
        samples = []
        for i in range(110):
            start = perf_counter_ns()
            output = model(rgb, gps)["logits"]
            elapsed = perf_counter_ns() - start
            if i >= 10:
                samples.append(elapsed / 1e6)
        assert torch.isfinite(output).all()
        rows.append(dict(stage=stage, vision=vision, sha256=digest, cpu=platform.processor(),
                         torch=torch.__version__, threads=1, batch=1, repeats=len(samples),
                         median_ms=np.median(samples), p95_ms=np.percentile(samples, 95)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    benchmark()
