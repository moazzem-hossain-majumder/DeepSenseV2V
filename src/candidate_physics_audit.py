"""Audit candidate coverage from explicitly development-only prediction files.

Run from the repository root: python -m src.candidate_physics_audit
"""
from itertools import product
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import j0

from src.steady_plan import PLAN as STEADY
from src.widecheck_plan import PLAN as WIDE
from src.width_plan import PLAN as FIRST_WIDE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/statistical_audit"
SEEDS = (42, 7, 13)
WIDTHS = (5, 10, 20, 40, 64)


def trained_path(width, scenario, seed, vision):
    if width == 20 and seed == 42:
        family, initial = ("robust", 182) if vision else ("transfer", 165)
        directory = f"results/{family}_v1/stage{initial + 2 * (scenario-36)}"
    else:
        plans = STEADY if width == 20 else FIRST_WIDE + WIDE
        directory, = [p["directory"] for p in plans if p["kind"] == "train"
                      and (p["holdout"], p["seed"], p["vision"]) == (scenario, seed, vision)]
    return ROOT / directory / "unseen_predictions.npz"


def evaluate(power, candidates, selected, scenario, arm, seed):
    # All sets originate from model/GPS scores before evaluation against powers.
    included = np.zeros_like(power, dtype=bool)
    np.put_along_axis(included, candidates, True, axis=1)
    assert np.take_along_axis(included, selected, axis=1).all()
    full = power.max(1)
    eligible = np.take_along_axis(power, candidates, axis=1).max(1)
    chosen = np.take_along_axis(power, selected, axis=1).max(1)
    total, excluded, ranked = full - chosen, full - eligible, eligible - chosen
    np.testing.assert_allclose(total, excluded + ranked, atol=1e-10)
    assert np.all(excluded >= 0) and np.all(ranked >= 0)
    for threshold in (3, 10):
        miss = total > threshold
        out = excluded > threshold
        inside = miss & ~out
        np.testing.assert_array_equal(miss.astype(int), out.astype(int) + inside.astype(int))
        yield dict(scenario=scenario, arm=arm, seed=seed, width=candidates.shape[1],
                   threshold_db=threshold, windows=len(power), miss=miss.mean(), exclusion=out.mean(),
                   ranking=inside.mean(), total_db=total.mean(), exclusion_db=excluded.mean(),
                   ranking_db=ranked.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in (36, 37, 38, 39):
        with np.load(ROOT / f"results/conservative_v1/stage44/baseline_without{s}_unseen.npz") as g:
            ids, power = g["indices"], g["profiles"].astype(float)
            assert np.all(g["scenarios"] == s) and len(np.unique(ids)) == len(ids)
            order = np.argsort(-g["logits"], axis=1, kind="stable")
        for k in WIDTHS:
            candidates = order[:, :k]
            rows.extend(evaluate(power, candidates, order[:, :5], s, "geometry", 0))
            # Alternating stride as a deliberately simple dispersion diagnostic.
            # Uses ranks of the existing angle scores, without a physical beamwidth assumption.
            spread = candidates[:, np.linspace(0, k-1, 5, dtype=int)]
            rows.extend(evaluate(power, candidates, spread, s, "rank_spread", 0))
            if k not in (20, 40):
                continue
            for seed, visual in product(SEEDS, (False, True)):
                with np.load(trained_path(k, s, seed, visual)) as p:
                    np.testing.assert_array_equal(p["indices"], ids)
                    np.testing.assert_array_equal(p["profiles"], power)
                    selected = np.argsort(-p["logits"], axis=1, kind="stable")[:, :5]
                rows.extend(evaluate(power, candidates, selected, s, "visual" if visual else "gps", seed))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "candidate_width_by_fold.csv", index=False)
    summary = []
    for (k, arm, t), part in frame.groupby(["width", "arm", "threshold_db"]):
        for weighting in ("macro", "pooled"):
            w = np.ones(len(part)) if weighting == "macro" else part.windows
            record = {c: np.average(part[c], weights=w) for c in
                      ("miss", "exclusion", "ranking", "total_db", "exclusion_db", "ranking_db")}
            summary.append(dict(width=k, arm=arm, threshold_db=t, weighting=weighting,
                                exclusion_share=record["exclusion"]/record["miss"], **record))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "candidate_width_summary.csv", index=False)
    headline = summary.query("width==20 and arm=='visual' and weighting=='macro' and threshold_db==10").iloc[0]
    assert round(100 * headline.exclusion_share, 1) == 84.7
    # Purely illustrative analysis. Both arms receive identical dwell and scheduling assumptions.
    budget = []
    for probes, dwell_us, parallel, shared_ms, frame_ms in product((5, 256), (10, 25, 50, 100),
                                                            (1, 4), (0, 1, 4), (10, 20, 50)):
        duration = np.ceil(probes / parallel) * dwell_us / 1000 + shared_ms
        budget.append(dict(probes=probes, dwell_us=dwell_us, ideal_parallel=parallel,
            processing_feedback_switch_ms=shared_ms, frame_ms=frame_ms, duration_ms=duration,
            fits=duration<=frame_ms, payload_fraction=max(0, 1-duration/frame_ms)))
    pd.DataFrame(budget).to_csv(OUT / "illustrative_airtime.csv", index=False)
    records = []
    for speed in (5, 15, 30):
        fd = 60e9 * speed / 3e8
        records.append(dict(speed_ms=speed, maximum_los_shift_hz=fd, half_cycle_us=.5e6/fd,
                clarke_amplitude_half_us=brentq(lambda x:j0(x)-.5, 0, 2.4049)/(2*pi*fd)*1e6))
    pd.DataFrame(records).to_csv(OUT / "illustrative_doppler.csv", index=False)


if __name__ == "__main__":
    main()
