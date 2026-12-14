"""Unit and regression tests for Phase 1 fair baselines (phase1_baselines_v9)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V8_OUT = ROOT / "results" / "feedback_v8"
V9_OUT = ROOT / "results" / "phase1_v9"


def _synthetic_bundle(seed=11):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(187, 256))
    ix = np.arange(27, 187)
    guide = np.tile(np.array([10, 74, 138, 202, 32]), (len(ix), 1))
    uncertain = (np.arange(len(ix)) % 3) == 0
    return dict(
        p=p,
        ix=ix,
        starts=np.array([0]),
        lengths=np.array([187]),
        uncertain=uncertain,
    ), guide


def test_track_v9_strictly_causal_and_valid():
    from src.phase1_baselines_v9 import track_v9

    d, guide = _synthetic_bundle()
    init = np.array([161, 31, 36, 156, 166])
    t0 = 60
    p_future_mutated = d["p"].copy()
    p_future_mutated[t0:] = -p_future_mutated[t0:] + 25.0
    d_mut = dict(d, p=p_future_mutated)

    for mode in ("fixed_mix", "hybrid", "panel_particle_rf", "panel_particle_gps"):
        g = None if mode == "panel_particle_rf" else guide
        base = track_v9(d, 24, init, mode, k=5, guide=g)
        mut = track_v9(d_mut, 24, init, mode, k=5, guide=g)

        assert base.shape == (len(d["ix"]), 5)
        assert (base >= 0).all() and (base < 256).all()
        assert (np.diff(np.sort(base, axis=1), axis=1) > 0).all()

        # Mutating p[t >= t0] cannot affect decisions at rows t < t0 + lag (here lag=24 -> t < 84, ix = t - 27 < 57).
        # Specifically at t0 itself (and up to t0 + 23), decisions must be bit-for-bit identical.
        cutoff = t0 - 27 + 24
        np.testing.assert_array_equal(base[:cutoff], mut[:cutoff])


def test_phase1_v9_matches_v8_reference_policies():
    v8_test = pd.read_csv(V8_OUT / "test_summary.csv", index_col=[0, 1])
    v9_test = pd.read_csv(V9_OUT / "test_summary.csv", index_col=[0, 1])

    metrics = ["hit", "loss", "severe", "score"]
    shared_methods = sorted(set(v8_test.index.get_level_values(1)) & set(v9_test.index.get_level_values(1)))
    assert {"menu_conditional", "fixed_mix24", "hybrid24"}.issubset(shared_methods)

    for grp in ("all", "slow", "mid", "moving", "crossing"):
        for method in shared_methods:
            np.testing.assert_allclose(
                v9_test.loc[(grp, method), metrics].to_numpy(),
                v8_test.loc[(grp, method), metrics].to_numpy(),
                atol=1e-9,
                rtol=0.0,
            )
