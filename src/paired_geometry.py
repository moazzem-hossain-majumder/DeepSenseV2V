"""Five-output comparison on saved development predictions only."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from src.candidate_physics_audit import ROOT, SEEDS, trained_path
from src.swin_comparison_plan import PLAN

OUT = ROOT / "results/paired_geometry"
STAGE = ROOT / "results/swin_comparison_v1/stage299"


def paired(path, reference, scenario, seed, vision):
    result = json.loads(path.with_name("result.json").read_text())
    config = result["config"]
    if (config["holdout"], config["seed"], config["vision"]) != (scenario, seed, vision):
        raise ValueError(f"Wrong configuration: {path}")
    digest = hashlib.sha256(path.with_name("best.pt").read_bytes()).hexdigest()
    if digest != result["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint mismatch: {path}")
    with np.load(path, allow_pickle=False) as pred:
        for key in ("indices", "profiles", "scenarios", "labels"):
            np.testing.assert_array_equal(pred[key], reference[key])
        return pred["logits"]


def rank(scores):
    if scores.ndim != 2 or scores.shape[1] != 256 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for 256 beams")
    return np.argsort(-scores, axis=1, kind="stable")


def outcomes(selected, power):
    if selected.shape != (len(power), 5) or (np.diff(np.sort(selected), axis=1) == 0).any():
        raise ValueError("Five distinct beams required")
    if selected.min() < 0 or selected.max() >= power.shape[1]:
        raise ValueError("Invalid beam")
    deficit = power.max(1) - np.take_along_axis(power, selected, axis=1).max(1)
    hit = (selected == power.argmax(1)[:, None]).any(1)
    panels = selected // 64
    return dict(hit=hit, success=deficit <= 3, severe=deficit > 10,
                alternative=(deficit <= 3) & ~hit, loss_db=deficit.astype(float),
                panel_count=1 + (np.diff(np.sort(panels), axis=1) != 0).sum(1),
                target_panel=(panels == power.argmax(1)[:, None] // 64).any(1))


def verify_pooled(frozen):
    with np.load(ROOT / "results/conservative_v1/stage44/baseline_pooled_val.npz") as data:
        reference = dict(data)
    assert len(np.unique(reference["indices"])) == len(reference["indices"]) == 16643
    for run in PLAN:
        if run["kind"] != "train" or run["holdout"] is not None:
            continue
        path = ROOT / run["directory"] / "val_predictions.npz"
        logits = paired(path, reference, None, run["seed"], run["vision"])
        arm = "rgb" if run["vision"] else "gps"
        for name, scores in [(arm, logits), ("geometry", reference["logits"])]:
            metrics = outcomes(rank(scores)[:, :5], reference["profiles"])
            rows = frozen[(frozen.seed == run["seed"]) & (frozen.arm == name)]
            start = 0
            for row in rows.itertuples():
                ix = slice(start, start + row.n)
                assert np.all(reference["scenarios"][ix] == row.scenario)
                for key in ("success", "hit", "alternative"):
                    np.testing.assert_equal(metrics[key][ix].sum(), getattr(row, key))
                np.testing.assert_allclose(metrics["loss_db"][ix].sum(), row.regret)
                start += row.n
            assert start == 16643
    return reference


def extract():
    pooled = verify_pooled(pd.read_csv(STAGE / "block_summary.csv").query("split == 'pooled'"))
    frozen = pd.read_csv(STAGE / "block_summary.csv").query("split == 'transfer'")
    records = []
    for scenario in (36, 37, 38, 39):
        path = ROOT / f"results/conservative_v1/stage44/baseline_without{scenario}_unseen.npz"
        with np.load(path, allow_pickle=False) as data:
            ref = dict(data)
        power = ref["profiles"]
        for key in ("profiles", "indices", "labels"):
            np.testing.assert_array_equal(ref[key], pooled[key][pooled["scenarios"] == scenario])
        assert np.isfinite(power).all() and np.all(ref["scenarios"] == scenario)
        assert np.all(np.diff(ref["indices"]) > 0)
        np.testing.assert_array_equal(power.argmax(1), ref["labels"])
        assert ((power == power.max(1, keepdims=True)).sum(1) == 1).all()
        order = rank(ref["logits"])
        for seed in SEEDS:
            choices = {"geometry": order[:, :5]}
            for width in (20, 40):
                choices[f"spread{width}"] = order[:, np.linspace(0, width-1, 5, dtype=int)]
            for vision, arm in [(False, "gps"), (True, "rgb")]:
                run, = [r for r in PLAN if r.get("holdout") == scenario
                        and r["seed"] == seed and r["vision"] == vision]
                path = ROOT / run["directory"] / "unseen_predictions.npz"
                choices[arm] = rank(paired(path, ref, scenario, seed, vision))[:, :5]
                for width in (20, 40):
                    path = trained_path(width, scenario, seed, vision)
                    selected = rank(paired(path, ref, scenario, seed, vision))[:, :5]
                    if not (selected[:, :, None] == order[:, None, :width]).any(2).all():
                        raise ValueError("Reranker escaped its eligible set")
                    choices[f"{arm}{width}"] = selected
            scores = {arm: outcomes(x, power) for arm, x in choices.items()}
            blocks = frozen[(frozen.scenario == scenario) & (frozen.seed == seed)]
            # Recover contiguous boundaries only if all three reference arms agree.
            start = 0
            for block in blocks[blocks.arm == "geometry"].itertuples():
                ix = slice(start, start + block.n)
                start += block.n
                for arm, metrics in scores.items():
                    if arm in ("geometry", "gps", "rgb"):
                        old = blocks[(blocks.arm == arm) & (blocks.block_key == block.block_key)].iloc[0]
                        for key in ("hit", "success", "alternative"):
                            np.testing.assert_equal(metrics[key][ix].sum(), old[key])
                        np.testing.assert_allclose(metrics["loss_db"][ix].sum(dtype=float), old.regret)
                    success = metrics["success"]
                    geo = scores["geometry"]["success"]
                    gps = scores["gps"]["success"]
                    records.append(dict(scenario=scenario, block=block.block_key, seed=seed,
                        arm=arm, n=block.n, gained=(success & ~geo)[ix].mean(),
                        lost=(geo & ~success)[ix].mean(), unique_vs_both=(success & ~geo & ~gps)[ix].mean(),
                        **{k: v[ix].mean() for k, v in metrics.items()}))
            assert start == len(power)
    return pd.DataFrame(records)


def summarize(frame):
    expected = {"geometry", "gps", "rgb", "gps20", "rgb20", "gps40", "rgb40", "spread20", "spread40"}
    keys = ["scenario", "block", "seed", "arm"]
    if set(frame.arm) != expected or frame.duplicated(keys).any():
        raise ValueError("Missing arms or duplicated observations")
    counts = frame.groupby(["scenario", "block"]).size()
    if not counts.eq(len(expected)*3).all() or list(counts.groupby(level=0).size()) != [3, 3, 3, 2]:
        raise ValueError("Incomplete block grid")
    if not frame.groupby(["scenario", "block", "arm"]).seed.apply(lambda x: set(x) == set(SEEDS)).all():
        raise ValueError("Unmatched seeds")
    reference = frame[frame.arm == "geometry"].set_index(keys[:3])
    aligned = reference.loc[pd.MultiIndex.from_frame(frame[keys[:3]])]
    np.testing.assert_array_equal(frame.n, aligned.n)
    np.testing.assert_allclose(frame.success, aligned.success.to_numpy() + frame.gained - frame.lost, atol=1e-12)
    np.testing.assert_allclose(frame.hit + frame.alternative, frame.success)
    rows = []
    for arm, part in frame.groupby("arm"):
        blocks = part.groupby(["scenario", "block"]).mean(numeric_only=True).reset_index()
        rng = np.random.default_rng(218)
        draws = np.zeros(4000)
        scenarios = []
        for sc, group in blocks.groupby("scenario"):
            n = group.n.to_numpy()
            delta = (group.gained - group.lost).to_numpy()
            idx = rng.integers(len(n), size=(4000, len(n)))
            draws += (delta*n)[idx].sum(1) / n[idx].sum(1) / 4
            metrics = {k: np.average(group[k], weights=n) for k in frame.columns[5:]}
            metrics["delta_vs_geometry"] = metrics["gained"] - metrics["lost"]
            scenarios.append(metrics)
            rows.append(dict(arm=arm, scenario=str(sc), **metrics))
        low, high = np.quantile(draws, [.025, .975])
        rows.append(dict(arm=arm, scenario="macro", **pd.DataFrame(scenarios).mean().to_dict(),
                         lower=low, upper=high))
    return pd.DataFrame(rows)


def plot(summary):
    import matplotlib.pyplot as plt

    rates = summary.pivot(index="arm", columns="scenario", values="success") * 100
    arms = ["geometry", "spread20", "spread40", "gps", "rgb", "gps20", "rgb20", "gps40", "rgb40"]
    labels = ["Geometry", "Spread 20", "Spread 40", "GPS", "GPS + RGB",
              "GPS K20", "GPS + RGB K20", "GPS K40", "GPS + RGB K40"]
    values = rates.loc[arms].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set(xticks=range(5), xticklabels=["S36", "S37", "S38", "S39", "Macro"],
           yticks=range(len(arms)), yticklabels=labels,
           title="Five-beam success within 3 dB (%) on excluded scenarios")
    for (row, column), value in np.ndenumerate(values):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if value > 58 else "black")
    fig.savefig(OUT / "comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries-only", action="store_true", help="Verify tracked block results without predictions")
    args = parser.parse_args()
    data = pd.read_csv(OUT / "blocks.csv") if args.summaries_only else extract()
    summary = summarize(data)
    if args.summaries_only:
        pd.testing.assert_frame_equal(summary, pd.read_csv(OUT / "summary.csv"), atol=1e-10, rtol=1e-10)
    else:
        OUT.mkdir(exist_ok=True)
        data.to_csv(OUT / "blocks.csv", index=False)
        summary.to_csv(OUT / "summary.csv", index=False)
    plot(summary)
    print(summary[summary.scenario.isin(["39", "macro"])].round(4).to_string(index=False))
