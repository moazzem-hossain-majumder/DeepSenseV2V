"""Rebuild public evidence in a separate directory with Python 3.11."""
import argparse
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "results"
    for folder in ("swin_comparison_v1/stage299", "statistical_audit", "scenario39_contributions_v1",
                   "rank_sensitivity", "paired_geometry"):
        (out / "results" / folder).mkdir(parents=True)
    for name in ("swin_comparison_v1/stage299/block_summary.csv", "swin_comparison_v1/stage299/reproduce.py",
                 "swin_comparison_v1/stage299/contrasts.json", "scenario39_contributions_v1/evidence.json",
                 "statistical_audit/robustness.py", "rank_sensitivity/blocks.csv", "rank_sensitivity/summary.csv",
                 "paired_geometry/blocks.csv", "paired_geometry/summary.csv"):
        shutil.copyfile(source/name, out/"results"/name)
    for script in ("swin_comparison_v1/stage299/reproduce.py", "statistical_audit/robustness.py"):
        subprocess.run([sys.executable, str(out/"results"/script)], check=True)
    sys.path.insert(0, str(ROOT))
    from src import paired_geometry, rank_sensitivity
    for module, folder in [(paired_geometry, "paired_geometry"), (rank_sensitivity, "rank_sensitivity")]:
        path = out/"results"/folder
        summary = module.summarize(pd.read_csv(path/"blocks.csv"))
        pd.testing.assert_frame_equal(summary, pd.read_csv(path/"summary.csv"), atol=1e-10)
        summary.to_csv(path/"summary.csv", index=False)
        if module is paired_geometry:
            module.OUT = path
        else:
            module.DEST = path
        module.plot(summary)
    paper = out/"paper"
    paper.mkdir()
    shutil.copyfile(ROOT/"paper/plot_full_codebook.py", paper/"plot_full_codebook.py")
    runpy.run_path(str(paper/"plot_full_codebook.py"), run_name="__main__")
    rates = pd.read_csv(out/"results/paired_geometry/summary.csv")
    rates = rates.query("scenario == 'macro'").set_index("arm").loc[["gps", "rgb"]]
    fig, ax = plt.subplots(figsize=(6, 2.2), layout="constrained")
    left = np.zeros(2)
    for values, label, color in [(rates.hit, "Exact", "#17496b"),
                                 (rates.alternative, "Alternative only", "#75c4ac"),
                                 (1-rates.success, "Miss", "#d9e0e7")]:
        bars = ax.barh(["GPS", "GPS + RGB"], 100*values, left=left, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f%%", label_type="center",
                     color="white" if label == "Exact" else "black")
        left += 100*values.to_numpy()
    np.testing.assert_allclose(left, 100)
    ax.invert_yaxis()
    ax.set(xlim=(0,100), xlabel="Equal-scenario share of validation windows (%)")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0,1), frameon=False)
    fig.savefig(paper/"transfer_beam_outcomes.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="New directory for reconstructed tables and figures")
    main(parser.parse_args().output.resolve())
