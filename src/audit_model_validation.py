"""Recompute transfer diagnostics using only independently saved validation predictions."""
import csv
import json
from pathlib import Path

import numpy as np

from src.swin_comparison_plan import PLAN, ROOT

OUT = ROOT / "results/statistical_audit"


def summarize(z, p, y):
    scores = z.astype(np.float64)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    row = np.arange(len(y))
    assert np.isfinite(scores).all() and np.isfinite(p).all()
    assert np.all(y == p.argmax(1)) and np.all((p == p.max(1, keepdims=True)).sum(1) == 1)
    hit = (order == y[:, None]).any(1)
    best = np.take_along_axis(p, order, axis=1).max(1)
    loss = p.max(1) - best
    success = loss <= 3
    same_panel = order // 64 == y[:, None] // 64
    offset = np.abs(order % 64 - y[:, None] % 64)
    panel_count = 1 + (np.diff(np.sort(order // 64, axis=1), axis=1) != 0).sum(1)
    prob = np.exp(scores - scores.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    return dict(hit=hit.mean(), success=success.mean(), alternative=(success & ~hit).mean(),
                mean_loss=loss.mean(), top1_loss=(p.max(1)-p[row, order[:, 0]]).mean(),
                entropy_bits=(-(prob * np.log2(prob.clip(1e-300))).sum(1)).mean(),
                confidence=prob.max(1).mean(), top1_hit=(order[:, 0] == y).mean(),
                panel_count=panel_count.mean(), best_panel_present=same_panel.any(1).mean(),
                nearby_index_present=(same_panel & (offset <= 2)).any(1).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for plan in PLAN:
        held = plan.get("holdout")
        if not held:
            continue
        path = ROOT / plan["directory"] / "unseen_predictions.npz"
        geometry = ROOT / f"results/conservative_v1/stage44/baseline_without{held}_unseen.npz"
        with np.load(path, allow_pickle=False) as pred, np.load(geometry, allow_pickle=False) as geo:
            for key in ("indices","labels","profiles","scenarios"):
                np.testing.assert_array_equal(pred[key], geo[key])
            assert np.all(pred["scenarios"] == held)
            arms = [("rgb" if plan["vision"] else "gps",pred)]
            if not plan["vision"]:
                arms.append(("geometry",geo))
            for arm, data in arms:
                rows.append(dict(scenario=held, seed=plan["seed"],arm=arm,n=len(data["labels"]),
                                 **summarize(data["logits"],data["profiles"],data["labels"])))
    with (OUT / "model_validation_diagnostics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metrics=list(rows[0])[4:]
    macro={arm:{k:np.mean([r[k] for r in rows if r["arm"]==arm]).item() for k in metrics}
           for arm in ("rgb","gps","geometry")}
    print(json.dumps(macro,indent=2))


if __name__ == "__main__":
    main()
