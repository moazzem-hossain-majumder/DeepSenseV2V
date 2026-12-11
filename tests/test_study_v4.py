"""Replay, freeze, anchor, and 2-miss stop-rule verification tests for Study V4."""
import json
import unittest
import numpy as np
import pandas as pd
import pytest

from src.beyond64 import c
from src.dev_export import BASE
from src.study_v2_common import SEEDS, verify_five_beam_invariants, verify_isolated_shards
from src.study_v4_common import V4_ROOT, evaluate_against_champion
from src.study_v4_f15 import mine_power_anchors


class TestStudyV4(unittest.TestCase):
    @pytest.mark.synthetic
    def test_power_anchors_pick_unique_best_db_savers(self):
        p = np.zeros((4, 256), dtype=np.float32)
        p[:, 0] = 20.0
        # Beam 45 rescues all 4 K64-excluded rows from 0 dB to 19 dB
        p[:, 45] = 19.0
        p[:, 10] = 5.0
        order = np.tile(np.arange(64, dtype=np.uint8), (4, 1))
        # Make beam 0 outside K64 by shifting order to 1..64
        order = np.tile(np.arange(1, 65, dtype=np.uint8), (4, 1))
        scenarios = np.array([36, 36, 38, 39], dtype=np.int32)
        picks = mine_power_anchors(p, order, scenarios, k_picks=4)
        self.assertEqual(len(picks), 4)
        self.assertEqual(len(set(picks)), 4)
        self.assertIn(picks[0], (0, 45))

    @pytest.mark.synthetic
    def test_stop_rule_rejects_noise_and_accepts_clear_win(self):
        # Pure synthetic 4-scenario bundle (4 blocks per scenario) so public CI needs no private shards
        n_per_s = 120
        vb = {}
        champ = {sd: {} for sd in SEEDS}
        better = {sd: {} for sd in SEEDS}
        base_set = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.uint8), (n_per_s, 1))
        win_set = np.tile(np.array([0, 1, 2, 3, 10], dtype=np.uint8), (n_per_s, 1))
        for s in c.SCENARIOS:
            p = np.full((n_per_s, 256), -30.0, dtype=np.float32)
            p[:, 10] = -10.0  # optimal beam outside [0..4]
            # Vary block-level deficit on [0..4] so bootstrap CI has nonzero variance across 4 blocks
            p[0:30, 0] = -12.0     # block 0: 2 dB loss (within 3 dB)
            p[30:60, 0] = -14.0    # block 1: 4 dB loss (> 3 dB miss)
            p[60:90, 0] = -15.0    # block 2: 5 dB loss (> 3 dB miss)
            p[90:120, 0] = -16.0   # block 3: 6 dB loss (> 3 d dB miss)
            blocks = np.repeat(np.arange(4, dtype=np.int64), n_per_s // 4)
            order = np.tile(np.arange(64, dtype=np.uint8), (n_per_s, 1))
            vb[s] = dict(p=p, blocks=blocks, order=order, gps_base=base_set.copy(), ix=np.arange(8, n_per_s))
            for sd in SEEDS:
                champ[sd][s] = base_set.copy()
                b_arr = base_set.copy()
                b_arr[8:] = win_set[8:]
                better[sd][s] = b_arr

        r0_syn = {s: base_set.copy() for s in c.SCENARIOS}
        ev_same = evaluate_against_champion(champ, vb, champ, "f14_syn", "same_test", r0_picks_by_s=r0_syn)
        self.assertFalse(ev_same["summary"]["v4_win"])

        ev_win = evaluate_against_champion(better, vb, champ, "f14_syn", "win_test", r0_picks_by_s=r0_syn)
        self.assertTrue(ev_win["summary"]["v4_win"])

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (V4_ROOT / "f15_power_anchors_multihorizon/choices36_seed218.npz").exists(),
                         "Requires local isolated shards and F15")
    def test_f15_replay_and_freeze(self):
        self._verify_v4_dir("f15_power_anchors_multihorizon", suffix=".joblib")

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (V4_ROOT / "f16_exact_set_db_huber/choices36_seed218.npz").exists(),
                         "Requires local isolated shards and F16")
    def test_f16_replay_and_freeze(self):
        self._verify_v4_dir("f16_exact_set_db_huber", suffix=".joblib")

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (V4_ROOT / "f17_gpu_anchored_residual_net/choices36_seed218.npz").exists(),
                         "Requires F17")
    def test_f17_replay_and_freeze(self):
        self._verify_v4_dir("f17_gpu_anchored_residual_net", suffix=".pt")

    def _verify_v4_dir(self, fname, suffix):
        verify_isolated_shards()
        fdir = V4_ROOT / fname
        freeze = json.loads((fdir / "freeze.json").read_text(encoding="utf-8"))
        summary = pd.read_csv(fdir / "summary.csv").set_index("method")
        seeds_df = pd.read_csv(fdir / "seeds.csv")
        for s in c.SCENARIOS:
            fpath = fdir / f"fold{s}.json"
            self.assertEqual(c.digest(fpath), freeze["folds"][str(s)])
            fmeta = json.loads(fpath.read_text(encoding="utf-8"))
            self.assertEqual(fmeta["train"], [i for i in c.SCENARIOS if i != s])
            self.assertEqual(c.digest(fpath.with_suffix(suffix)), fmeta["sha256"])

            with np.load(BASE / f"baseline_without{s}_unseen.npz") as ref, np.load(c.ROOT / f"results/trajectory_v1/choices{s}.npz") as tr_ch:
                p = ref["profiles"].astype(float)
                gps = tr_ch["shift_9"].astype(int)
                row_ix = np.arange(len(p))[:, None]
                for sd in SEEDS:
                    with np.load(fdir / f"choices{s}_seed{sd}.npz") as ch:
                        ids = ch["primary"].astype(int)
                    verify_five_beam_invariants(ids, gps_base=gps, enforce_warmup=True)
                    hit = (p.max(1) - p[row_ix, ids].max(1)) <= 3.0
                    logged = seeds_df.query("seed==@sd").iloc[0][f"s{s}"]
                    self.assertAlmostEqual(100.0 * hit.mean(), logged, places=6)

        self.assertAlmostEqual(seeds_df["hit_3db"].mean(), summary.loc[fname, "hit_3db"], places=6)
        self.assertAlmostEqual(seeds_df["apl_db"].mean(), summary.loc[fname, "apl_db"], places=6)


if __name__ == "__main__":
    unittest.main()
