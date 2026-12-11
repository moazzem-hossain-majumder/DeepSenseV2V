"""Replay, freeze, isolation, and submodular 1-swap monotonicity tests for Study V3."""
import json
import unittest
import numpy as np
import pandas as pd
import pytest
import torch

from src.beyond64 import c
from src.dev_export import BASE
from src.study_v2_common import SEEDS, verify_five_beam_invariants, verify_isolated_shards
from src.study_v3_f11 import OUT as F11_OUT
from src.study_v3_f12_gpu import OUT as F12_OUT, eval_set_utility, submodular_greedy_swap
from src.study_v3_f13_hybrid import OUT as F13_OUT
from src.study_v3_f14_power import OUT as F14_OUT


class TestStudyV3(unittest.TestCase):
    @pytest.mark.synthetic
    def test_submodular_greedy_and_swap_monotone_unique(self):
        torch.manual_seed(7)
        B, M, C = 32, 16, 256
        pi = torch.softmax(torch.randn(B, M), dim=-1)
        P = torch.sigmoid(torch.randn(B, M, C) * 1.5 - 1.0)
        g_hat = torch.rand(B, C)

        S_greedy = submodular_greedy_swap(pi, P, g_hat, beta=0.05, swap_passes=0)
        S_swap = submodular_greedy_swap(pi, P, g_hat, beta=0.05, swap_passes=3)

        self.assertEqual(S_swap.shape, (B, 5))
        s_np = np.sort(S_swap.numpy(), axis=1)
        self.assertTrue((np.diff(s_np, axis=1) > 0).all())
        self.assertTrue(S_swap.min() >= 0 and S_swap.max() <= 255)

        u_g = eval_set_utility(pi, P, g_hat, S_greedy, beta=0.05)
        u_s = eval_set_utility(pi, P, g_hat, S_swap, beta=0.05)
        self.assertTrue(torch.all(u_s >= u_g - 1e-6))

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (F11_OUT / "choices36_seed218.npz").exists(), "Requires local Study V3 Family 11")
    def test_f11_replay_and_freeze(self):
        self._verify_dir(F11_OUT, "f11_synthesis_hgb_panel_slot", suffix=".joblib")

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (F12_OUT / "choices36_seed218.npz").exists(), "Requires local Study V3 Family 12")
    def test_f12_replay_and_freeze(self):
        self._verify_dir(F12_OUT, "f12_gpu_neural_setcover", suffix=".pt")

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (F13_OUT / "choices36_seed218.npz").exists(), "Requires local Study V3 Family 13")
    def test_f13_replay_and_freeze(self):
        self._verify_dir(F13_OUT, "f13_gpu_hybrid_ensemble", suffix=None)

    @pytest.mark.local_data
    @unittest.skipUnless((c.DEST / "val_36.npz").exists() and (F14_OUT / "choices36_seed218.npz").exists(), "Requires local Study V3 Family 14")
    def test_f14_replay_and_freeze(self):
        self._verify_dir(F14_OUT, "f14_power_aware_f11", suffix=".joblib")

    def _verify_dir(self, fdir, method_name, suffix):
        verify_isolated_shards()
        freeze = json.loads((fdir / "freeze.json").read_text(encoding="utf-8"))
        summary = pd.read_csv(fdir / "summary.csv").set_index("method")
        seeds_df = pd.read_csv(fdir / "seeds.csv")
        for s in c.SCENARIOS:
            fpath = fdir / f"fold{s}.json"
            self.assertEqual(c.digest(fpath), freeze["folds"][str(s)])
            fmeta = json.loads(fpath.read_text(encoding="utf-8"))
            self.assertEqual(fmeta["train"], [i for i in c.SCENARIOS if i != s])
            if suffix is not None:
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
                    logged = seeds_df.query("method==@method_name and seed==@sd").iloc[0][f"s{s}"]
                    self.assertAlmostEqual(100.0 * hit.mean(), logged, places=6)

        self.assertAlmostEqual(
            seeds_df.query("method==@method_name")["macro"].mean(),
            summary.loc[method_name, "macro"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
