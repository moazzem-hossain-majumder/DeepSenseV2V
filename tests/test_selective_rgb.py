import unittest
import json
import numpy as np
import pytest
from src.selective_rgb import c,gate_data,OUT,rgb
from src.dev_export import BASE


class TestSelective(unittest.TestCase):
    def test_crossfit(self):
        from itertools import combinations
        cache = {p:{s:(p,s) for s in c.SCENARIOS if s not in p} for p in combinations(c.SCENARIOS,2)}
        for s in c.SCENARIOS:
            for pair,held in gate_data(s,cache):
                self.assertEqual(set(pair)|{held},set(c.SCENARIOS)-{s})
                self.assertNotIn(held,pair)

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'summary.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Local development archives required')
    def test_replay(self):
        import pandas as pd
        scores = pd.read_csv(OUT/'summary.csv',index_col=0)
        diag = pd.read_csv(OUT/'conditions.csv')
        unreachable = misses = 0
        for s in c.SCENARIOS:
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as picks:
                p = ref['profiles'].astype(float)
                useful = p>=p.max(1,keepdims=True)-3
                order = np.argsort(-ref['logits'],axis=1,kind='stable')[:,:64]
                r = np.arange(len(p))[:,None]
                hits = {}
                for key in picks.files:
                    ids = picks[key]
                    self.assertTrue(((ids==picks['gps']).all(1)|(ids==picks['both']).all(1)).all())
                    self.assertTrue((np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all())
                    self.assertTrue((ids[:,:,None]==order[:,None,:]).any(2).all())
                    hits[key] = useful[r,ids].any(1)
                    self.assertAlmostEqual(100*hits[key].mean(),scores.loc[key,str(s)])
                self.assertAlmostEqual(100*(hits['gps']|hits['both']).mean(),scores.loc['oracle',str(s)])
                unreachable += int((~useful[r,order].any(1)).sum())
                misses += int((~hits['gps']).sum())
                grouped = diag[diag.scenario==s].groupby('field').sum()
                self.assertTrue((grouped.gains==(hits['both']&~hits['gps']).sum()).all())
                self.assertTrue((grouped.losses==(hits['gps']&~hits['both']).sum()).all())
        print('Total GPS misses, outside K64:',misses,unreachable)
