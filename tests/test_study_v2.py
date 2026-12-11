"""Replay, leakage, causality, and freeze verification tests for Study V2."""
import json
import unittest
import numpy as np
import pandas as pd
import pytest

from src.beyond64 import c
from src.dev_export import BASE
from src.study_v2_common import (
    CACHE_DIR,
    SEEDS,
    build_crossfit_cache,
    passes_operational_rule,
    verify_five_beam_invariants,
    verify_isolated_shards,
)
from src.study_v2_families import FAMILY_ORDER, OUT_ROOT, causal_sequence_ema


class TestStudyV2(unittest.TestCase):
    @pytest.mark.synthetic
    def test_operational_rule_thresholds(self):
        good = dict(delta_ref_pp=0.25, wins_vs_ref=3, loso_ref_min=0.05, loss_vs_ref_db=0.08)
        ok, reasons = passes_operational_rule(good)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

        bad_loso = dict(delta_ref_pp=0.50, wins_vs_ref=3, loso_ref_min=-0.01, loss_vs_ref_db=-0.2)
        ok, reasons = passes_operational_rule(bad_loso)
        self.assertFalse(ok)
        self.assertTrue(any("loso_ref_min" in r for r in reasons))

    @pytest.mark.synthetic
    def test_causal_ema_no_future_or_cross_sequence_leak(self):
        ix = np.concatenate([np.arange(8, 20), 187 + np.arange(8, 20)])
        scenarios = np.full(len(ix), 36, dtype=np.int32)
        scores = np.arange(len(ix) * 4, dtype=np.float64).reshape(len(ix), 4)
        sm_orig = causal_sequence_ema(scores, scenarios, ix, alpha=0.25)

        # Mutate future window inside sequence 0 (position 11 -> index 3) and sequence 1
        scores_mut = scores.copy()
        scores_mut[5:, :] = 9999.0
        sm_mut = causal_sequence_ema(scores_mut, scenarios, ix, alpha=0.25)
        np.testing.assert_allclose(sm_orig[:5], sm_mut[:5])

        # Mutate sequence 0 completely; sequence 1 (indices 12:) must remain identical
        scores_seq0 = scores.copy()
        scores_seq0[:12, :] = -500.0
        sm_seq0 = causal_sequence_ema(scores_seq0, scenarios, ix, alpha=0.25)
        np.testing.assert_allclose(sm_orig[12:], sm_seq0[12:])

    @pytest.mark.local_data
    @unittest.skipUnless((CACHE_DIR / "outer_pairs.joblib").exists() and (CACHE_DIR / "inner_pairs.joblib").exists(),
                         "Requires built Study V2 local joblib caches")
    def test_inner_cache_isolation(self):
        cache = build_crossfit_cache()
        for pair, bundle in cache["inner"].items():
            uniq_s = set(np.unique(bundle["scenarios"]).tolist())
            self.assertEqual(uniq_s, set(pair))
            self.assertEqual(len(bundle["x"]), len(bundle["p"]))
            # Verify no duplicate (scenario, ix) pairs
            pairs = np.column_stack((bundle["scenarios"], bundle["ix"]))
            self.assertEqual(len(np.unique(pairs, axis=0)), len(pairs))

    @pytest.mark.local_data
    @unittest.skipUnless((c.ROOT / "results/controls_v1/choices36.npz").exists() and (BASE / "baseline_without36_unseen.npz").exists(),
                         "Requires local simple controls outputs and Stage 44 profiles")
    def test_controls_replay(self):
        ctrl_dir = c.ROOT / "results/controls_v1"
        freeze = json.loads((ctrl_dir / "freeze.json").read_text(encoding="utf-8"))
        summary = pd.read_csv(ctrl_dir / "summary.csv").set_index("method")
        for s in c.SCENARIOS:
            fpath = ctrl_dir / f"fold{s}.json"
            self.assertEqual(c.digest(fpath), freeze[str(s)])
            with np.load(BASE / f"baseline_without{s}_unseen.npz") as ref, np.load(ctrl_dir / f"choices{s}.npz") as ch:
                p = ref["profiles"].astype(float)
                gps = ch["gps_unchanged"].astype(int)
                row_ix = np.arange(len(p))[:, None]
                for m in ch.files:
                    ids = ch[m].astype(int)
                    enforce = m not in ("const_rescue_1_allwin", "fixed_5_nogps")
                    verify_five_beam_invariants(ids, gps_base=gps, enforce_warmup=enforce)
                    hit = (p.max(1) - p[row_ix, ids].max(1)) <= 3.0
                    self.assertAlmostEqual(100.0 * hit.mean(), summary.loc[m, f"s{s}"], places=6)

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (OUT_ROOT / "f01_context_switch/choices36_seed218.npz").exists(),
                         "Requires local isolated shards and Study V2 predictions")
    def test_families_replay_and_freezes(self):
        verify_isolated_shards()
        for fname in FAMILY_ORDER:
            fdir = OUT_ROOT / fname
            if not (fdir / "freeze.json").exists():
                continue
            freeze = json.loads((fdir / "freeze.json").read_text(encoding="utf-8"))
            summary = pd.read_csv(fdir / "summary.csv").set_index("method")
            seeds_df = pd.read_csv(fdir / "seeds.csv")
            for s in c.SCENARIOS:
                fpath = fdir / f"fold{s}.json"
                self.assertEqual(c.digest(fpath), freeze["folds"][str(s)])
                fmeta = json.loads(fpath.read_text(encoding="utf-8"))
                self.assertEqual(fmeta["train"], [i for i in c.SCENARIOS if i != s])
                self.assertEqual(c.digest(fpath.with_suffix(".joblib")), fmeta["sha256"])

                with np.load(BASE / f"baseline_without{s}_unseen.npz") as ref, np.load(c.ROOT / f"results/trajectory_v1/choices{s}.npz") as tr_ch:
                    p = ref["profiles"].astype(float)
                    gps = tr_ch["shift_9"].astype(int)
                    row_ix = np.arange(len(p))[:, None]
                    for sd in SEEDS:
                        with np.load(fdir / f"choices{s}_seed{sd}.npz") as ch:
                            ids = ch["primary"].astype(int)
                        verify_five_beam_invariants(ids, gps_base=gps, enforce_warmup=True)
                        hit = (p.max(1) - p[row_ix, ids].max(1)) <= 3.0
                        logged = seeds_df.query("method==@fname and seed==@sd").iloc[0][f"s{s}"]
                        self.assertAlmostEqual(100.0 * hit.mean(), logged, places=6)
            self.assertAlmostEqual(
                seeds_df.query("method==@fname")["macro"].mean(),
                summary.loc[fname, "macro"],
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
