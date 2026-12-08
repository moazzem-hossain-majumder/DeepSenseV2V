"""Rebuild the manuscript figure from saved Stage 299 development summaries."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"


def main():
    records = json.loads((RESULTS / "swin_comparison_v1/stage299/contrasts.json").read_text())
    rows = [next(r for r in records if r["metric"] == "success" and r["split"] == split
                 and r["comparator"] == comparator)
            for split, comparator in [("pooled", "gps"), ("transfer", "gps"),
                                       ("pooled_minus_transfer", "matched_gps_gain")]]
    scenarios = pd.read_csv(RESULTS / "statistical_audit/per_scenario.csv")
    scenarios = scenarios[scenarios.contrast == "transfer_rgb_minus_gps"].sort_values("scenario")
    np.testing.assert_allclose(scenarios.hit + scenarios.alternative, scenarios.success)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.45), layout="constrained")
    for y, row in enumerate(rows):
        lo, hi = row["interval"]
        left.hlines(y, lo, hi, color="#1e5673", linewidth=2)
        left.plot(row["difference"], y, "o", color="#1e5673")
    left.set(yticks=range(3), yticklabels=["Pooled", "Transfer", "Pooled − transfer"],
             title="(a) Within 3 dB")
    for offset, metric, marker, label in [(-.16, "hit", "o", "Exact"),
            (0, "alternative", "^", "Alternative only"), (.16, "success", "s", "Within 3 dB")]:
        right.scatter(scenarios[metric], np.arange(len(scenarios)) + offset,
                      label=label, marker=marker, s=27)
    right.set(yticks=range(4), yticklabels=["S" + str(v) for v in scenarios.scenario],
              title="(b) Excluded scenario")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.32), ncol=3,
                 frameon=False, fontsize=8, columnspacing=.5, handletextpad=.15)
    for ax in (left, right):
        ax.axvline(0, color=".45", linestyle=":", zorder=0)
        ax.set_xlabel("Difference (percentage points)")
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(PAPER / "full_codebook_contrasts.pdf", metadata={"CreationDate": None})
    fig.savefig(PAPER / "full_codebook_contrasts.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
