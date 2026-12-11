"""Public synthetic-fixture and tracked-evidence tests for F14 and Locked Eval V1 (no private datasets required)."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.beyond64 import generate as generate_b64
from src.isolated_inputs import validate_inventory
from src.locked_eval_v1 import (
    OUT_DIR,
    causal_multihorizon_by_seq,
    compute_pos_in_seq,
    histories_by_seq,
    sha256_file,
)
from src.study_v2_common import verify_five_beam_invariants
from src.study_v3_f11 import f11_build_action_sets
from src.study_v3_f14_power import CAP_DB, decode_f14, f14_db_targets


def _synthetic_kinematics(n_seqs=(187, 186)):
    """Build synthetic multi-sequence GPS trajectories without reading any local dataset."""
    total = sum(n_seqs)
    seq_ids = np.concatenate([np.full(n, i + 10, dtype=np.int32) for i, n in enumerate(n_seqs)])
    rows = np.zeros((total, 5), dtype=np.int64)
    g = np.zeros((total, 5, 6), dtype=np.float64)
    t = np.zeros((total, 5), dtype=np.float64)
    cursor = 0
    abs_base = 1000
    for sq_i, n in enumerate(n_seqs):
        for w in range(n):
            r0 = abs_base + w
            rows[cursor] = r0 + np.arange(0, 10, 2)
            tt = rows[cursor] * 0.1
            t[cursor] = tt
            g[cursor, :, 0] = 33.4 + 1e-4 * tt
            g[cursor, :, 1] = -111.9 + 5e-5 * tt
            g[cursor, :, 2] = 0.8
            g[cursor, :, 3] = 33.4 + 8e-5 * tt
            g[cursor, :, 4] = -111.92 + 4e-5 * tt
            g[cursor, :, 5] = 0.9
            cursor += 1
        abs_base += 500
    return g, t, rows, seq_ids


@pytest.mark.synthetic
class TestF14AndLockedSynthetic(unittest.TestCase):
    def test_f14_db_targets_and_decode_invariants(self):
        n = 6
        p = np.full((n, 256), -40.0, dtype=np.float32)
        order = np.tile(np.arange(64, dtype=np.uint8), (n, 1))
        base = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.uint8), (n, 1))
        anchors = [100, 120, 140, 160, 180, 200, 220, 240]

        # Window 0: base[0] is optimal; slot 0 is uniquely essential (-35 vs -40 elsewhere)
        p[0, 0] = -10.0
        # Windows 1..5: K64 excluded, anchor 100 is optimal (-10 dB vs -40 dB)
        p[1:, 100] = -10.0

        slot_loss, resc_db, gap_k64 = f14_db_targets(p, order, base, anchors)
        self.assertEqual(slot_loss.shape, (n, 5))
        self.assertEqual(resc_db.shape, (n, 45))
        np.testing.assert_allclose(slot_loss[0, 0], CAP_DB, atol=1e-5)
        np.testing.assert_allclose(slot_loss[0, 1:], 0.0, atol=1e-5)
        self.assertAlmostEqual(float(gap_k64[0]), 0.0, places=5)
        np.testing.assert_allclose(gap_k64[1:], CAP_DB, atol=1e-5)
        # Anchor 100 sits at single offset index 15 (len(REL)=15 before anchors)
        self.assertAlmostEqual(float(resc_db[1, 15]), CAP_DB, places=5)

        opts = f11_build_action_sets(order, base, anchors)
        self.assertEqual(opts.shape, (n, 173, 5))
        for row_opts in opts:
            # Verify 5 strictly unique beams in 0..255 across all 173 actions
            self.assertTrue((np.diff(np.sort(row_opts.astype(int), axis=1), axis=1) > 0).all())
            self.assertTrue((row_opts >= 0).all() and (row_opts <= 255).all())

        # Gate off for window 0 -> unchanged GPS; gate on for windows 1..5 -> rescues anchor 100
        ex = np.array([0.05, 0.90, 0.90, 0.90, 0.90, 0.90], dtype=np.float32)
        bin_comp = dict(
            hl=np.zeros((n, 5), dtype=np.float32),
            hr=np.zeros((n, 45), dtype=np.float32),
            el=np.zeros((n, 5), dtype=np.float32),
            er=np.zeros((n, 45), dtype=np.float32),
            ex=ex,
        )
        db_comp = dict(
            hl_db=slot_loss,
            hr_db=resc_db,
            el_db=slot_loss,
            er_db=resc_db,
            k64_db=gap_k64,
        )
        cfg = ("joint_w65_ex15", 0.65, 1.5, "excl", 0.15, 0.005)
        picks = decode_f14(bin_comp, db_comp, cfg, order, base, anchors)
        verify_five_beam_invariants(picks, gps_base=base, enforce_warmup=False)
        np.testing.assert_array_equal(picks[0], base[0])
        for i in range(1, n):
            self.assertIn(100, picks[i].tolist())

    def test_sequence_186_and_causality_invariants(self):
        g, t, rows, seq_ids = _synthetic_kinematics(n_seqs=(187, 186))
        pos = compute_pos_in_seq(seq_ids)
        self.assertEqual(len(pos), 373)
        self.assertEqual(pos[186], 186)
        self.assertEqual(pos[187], 0)
        self.assertEqual(pos[-1], 185)

        ix, a9, t9 = histories_by_seq(g, t, rows, seq_ids, 9)
        self.assertEqual(len(ix), (187 - 8) + (186 - 8))
        mh_orig = causal_multihorizon_by_seq(g, t, rows, seq_ids, ix)
        self.assertEqual(mh_orig.shape, (len(ix), 7))
        self.assertTrue(np.isfinite(mh_orig).all())

        # Mutate sequence 1 completely -> sequence 0 outputs must be bit-identical (zero cross-sequence leak)
        g_mut = g.copy()
        g_mut[187:, :, :2] += 0.05
        mh_mut = causal_multihorizon_by_seq(g_mut, t, rows, seq_ids, ix)
        n0 = 187 - 8
        np.testing.assert_array_equal(mh_orig[:n0], mh_mut[:n0])

        # Mutate later window inside sequence 0 -> earlier positions remain identical (zero future leak)
        g_fut = g.copy()
        g_fut[40:187, :, 0] += 0.02
        mh_fut = causal_multihorizon_by_seq(g_fut, t, rows, seq_ids, ix)
        # Position index 15 corresponds to window 23 (since ix[0] is window 8); unaffected by windows >= 40
        np.testing.assert_array_equal(mh_orig[:20], mh_fut[:20])

    def test_cross_split_collision_and_sha256_tamper_detection(self):
        inv = [
            dict(split=sp, sha256="a" * 64, windows=[
                dict(id=i, scenario=36, block=f"36:{i}", inputs=[i * 10 + k for k in range(5)],
                     target=i * 10 + 8, images=[f"rgb/{i}_{k}.jpg" for k in range(10)])
            ])
            for i, sp in enumerate(["train", "val", "calib", "test"])
        ]
        validate_inventory(inv)
        # Force block collision between calib and test -> must raise
        inv[3]["windows"][0]["block"] = inv[2]["windows"][0]["block"]
        with self.assertRaises(ValueError):
            validate_inventory(inv)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ckpt.bin"
            p.write_bytes(b"frozen-model-bytes")
            h0 = sha256_file(p)
            p.write_bytes(b"frozen-model-bytex")
            self.assertNotEqual(h0, sha256_file(p))

    def test_beyond64_candidates_exclude_k64_overlap(self):
        order = np.arange(64, dtype=np.uint8)[None, :]
        base = order[:, :5]
        opts = generate_b64(order, base, [100, 120, 140, 160, 180, 200, 220, 240])
        self.assertEqual(opts.shape, (1, 124, 5))
        self.assertTrue((np.diff(np.sort(opts.astype(int), axis=2), axis=2) > 0).all())


@pytest.mark.public_evidence
class TestPublicLockedEvidenceHashes(unittest.TestCase):
    def test_locked_eval_csv_hashes_and_parity(self):
        freeze = json.loads((OUT_DIR / "freeze.json").read_text(encoding="utf-8"))
        for fname, expected in freeze["output_csv_sha256"].items():
            self.assertEqual(sha256_file(OUT_DIR / fname), expected, f"Hash mismatch for {fname}")

        comb = pd.read_csv(OUT_DIR / "combined_val_calib_test.csv")
        for sp in ("val", "calib", "test"):
            sp_df = pd.read_csv(OUT_DIR / f"{sp}_summary.csv")
            sub = comb[comb["split"] == sp].reset_index(drop=True)
            pd.testing.assert_frame_equal(sub, sp_df, atol=1e-10)
