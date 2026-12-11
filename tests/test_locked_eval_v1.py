"""Independent replay, hash integrity, and invariant checks for locked calib/test evaluation (V1)."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src import trajectory_v1 as tr
from src.beyond64 import c
from src.locked_eval_v1 import (
    LOCKED_DATA_DIR,
    METHODS_ORDER,
    OUT_DIR,
    PUB_CACHE,
    SCENARIOS,
    causal_multihorizon_by_seq,
    compute_pos_in_seq,
    histories_by_seq,
    sha256_file,
    verify_frozen_checkpoints,
)
from src.study_v2_common import SEEDS
from src.study_v2_families import causal_multihorizon_features


@pytest.mark.local_data
class TestLockedEvalV1(unittest.TestCase):
    @unittest.skipUnless((c.DEST / "val_38.npz").exists(), "Requires local isolated val_38 shard")
    def test_seq_helpers_match_legacy_on_val(self):
        with np.load(c.DEST / "val_38.npz") as f:
            g, t, rows = f["gps"], f["times"], f["rows"]
        seq_ids = np.repeat(np.arange(len(g) // 187, dtype=np.int32), 187)
        ix_seq, g9_s, t9_s = histories_by_seq(g, t, rows, seq_ids, 9)
        ix_leg, g9_l, t9_l = tr.histories(g, t, rows, 9)
        np.testing.assert_array_equal(ix_seq, ix_leg)
        np.testing.assert_array_equal(g9_s, g9_l)
        np.testing.assert_array_equal(t9_s, t9_l)

        mh_seq = causal_multihorizon_by_seq(g, t, rows, seq_ids, ix_seq)
        mh_leg = causal_multihorizon_features(np.full(len(ix_seq), 38, dtype=np.int32), ix_seq, "val")
        np.testing.assert_allclose(mh_seq, mh_leg, atol=1e-6)

    @unittest.skipUnless((PUB_CACHE / "manifest.jsonl").exists(), "Requires local publication_v1 manifest")
    def test_cross_split_disjointness(self):
        manifest = pd.read_json(PUB_CACHE / "manifest.jsonl", lines=True)
        for s in SCENARIOS:
            seen_blocks, seen_seqs, seen_rows = set(), set(), set()
            for sp in ("train", "val", "calib", "test"):
                sub = manifest[(manifest.scenario == s) & (manifest.split == sp)]
                blks = set(sub.block_key)
                seqs = set(sub.seq_index)
                rids = set(sub.y_index)
                for xi in sub.x_indices:
                    rids.update(xi)
                self.assertFalse(blks & seen_blocks)
                self.assertFalse(seqs & seen_seqs)
                self.assertFalse(rids & seen_rows)
                seen_blocks |= blks
                seen_seqs |= seqs
                seen_rows |= rids

    @unittest.skipUnless((LOCKED_DATA_DIR / "test_36.npz").exists() and (OUT_DIR / "choices_test_36.npz").exists(),
                         "Requires local locked calib/test shards and choice arrays")
    def test_freeze_hashes_and_independent_replay(self):
        freeze = json.loads((OUT_DIR / "freeze.json").read_text(encoding="utf-8"))
        self.assertEqual(verify_frozen_checkpoints(), freeze["checkpoints"])
        for name, expected_h in freeze["output_csv_sha256"].items():
            self.assertEqual(sha256_file(OUT_DIR / name), expected_h)
        for name, expected_h in freeze["shards"].items():
            self.assertEqual(sha256_file(LOCKED_DATA_DIR / f"{name}.npz"), expected_h)

        for sp in ("calib", "test"):
            summary_df = pd.read_csv(OUT_DIR / f"{sp}_summary.csv").set_index("method")
            self.assertEqual(list(summary_df.index), METHODS_ORDER)
            for s in SCENARIOS:
                with np.load(LOCKED_DATA_DIR / f"{sp}_{s}.npz") as f_d:
                    p = f_d["profiles"]
                    seq_ids = f_d["seq_index"]
                pos = compute_pos_in_seq(seq_ids)
                with np.load(OUT_DIR / f"choices_{sp}_{s}.npz") as f_c:
                    gps_base = f_c["gps_shift9"]
                    for m in METHODS_ORDER:
                        keys = [f"{m}_seed{sd}" for sd in SEEDS] if m.startswith("f1") else [m]
                        for k in keys:
                            arr = f_c[k]
                            self.assertEqual(arr.shape, (len(p), 5))
                            self.assertTrue((np.diff(np.sort(arr.astype(int), axis=1), axis=1) > 0).all())
                            if m != "geometry_contiguous":
                                np.testing.assert_array_equal(arr[pos < 8], gps_base[pos < 8])

            # Replay exact macro 3dB & APL for f14_power_aware_f11 and gps_shift9
            for m in ("gps_shift9", "f14_power_aware_f11"):
                seed_list = SEEDS if m.startswith("f1") else (218,)
                scen_3db, scen_apl = [], []
                for sd in seed_list:
                    s_3, s_a = [], []
                    key = f"{m}_seed{sd}" if m.startswith("f1") else m
                    for s in SCENARIOS:
                        with np.load(LOCKED_DATA_DIR / f"{sp}_{s}.npz") as f_d:
                            p = f_d["profiles"]
                        ids = np.load(OUT_DIR / f"choices_{sp}_{s}.npz")[key]
                        gap = p.max(1) - p[np.arange(len(p))[:, None], ids].max(1)
                        s_3.append(100.0 * float((gap <= 3.0).mean()))
                        s_a.append(float(gap.mean(dtype="d")))
                    scen_3db.append(np.mean(s_3))
                    scen_apl.append(np.mean(s_a))
                self.assertAlmostEqual(float(np.mean(scen_3db)), float(summary_df.loc[m, "hit_3db"]), places=9)
                self.assertAlmostEqual(float(np.mean(scen_apl)), float(summary_df.loc[m, "apl_db"]), places=9)


if __name__ == "__main__":
    unittest.main()
