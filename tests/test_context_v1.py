import unittest
import json
import numpy as np
import pytest
from src.context_v1 import OUT, SCENARIOS, GRID, choose, candidates
from src.dev_export import BASE


class TestContext(unittest.TestCase):
    def test_candidate_fallback_and_wrap(self):
        order = (np.arange(-31,33)%256)[None,:]
        base = [31,32,33,34,35]
        picks = candidates(order,base)
        self.assertEqual(picks.shape,(1,22,5))
        np.testing.assert_array_equal(picks[0,4],order[0,base])
        order[0] = np.roll(order[0],-31)
        np.testing.assert_array_equal(candidates(order,base)[0,4],[250,253,0,3,6])

    def test_threshold(self):
        np.testing.assert_array_equal(choose(np.array([[0,.005],[0,.006]]),.005),[0,1])

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'choices39.npz').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local validation and prediction archives')
    def test_replay(self):
        import pandas as pd
        summary = pd.read_csv(OUT/'summary.csv',index_col=0)
        wide = gained = lost = 0
        for s in SCENARIOS:
            meta = json.loads((OUT/f'fold{s}.json').read_text())
            self.assertEqual(set(map(int,meta['inner'])),set(SCENARIOS)-{s})
            self.assertEqual(GRID[np.argmax(np.mean(list(meta['inner'].values()),0))],
                             (meta['leaf'],meta['threshold']))
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as picks:
                p = ref['profiles'].astype(float)
                idx = np.argsort(-ref['logits'],kind='stable',axis=1)
                rank = np.argsort(idx,axis=1)
                r = rank[np.arange(len(p))[:,None],picks['joint']]
                self.assertTrue((r<64).all())
                wide += int((r>=20).any(1).sum())
                margin = p-p.max(1)[:,None]
                hit = (margin[np.arange(len(p))[:,None],picks['joint']]>=-3).any(1)
                ceiling = (margin[np.arange(len(p))[:,None],idx[:,:20]]>=-3).any(1)
                gained += int((hit&~ceiling).sum())
                lost += int((~hit&ceiling).sum())
                self.assertAlmostEqual(100*hit.mean(),summary.loc['joint',str(s)])
        print('Uses beyond K20, K20 exclusions recovered, K20 feasible misses:',wide,gained,lost)
