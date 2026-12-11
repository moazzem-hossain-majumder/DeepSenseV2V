import unittest
import json
import numpy as np
import pytest
from src.confidence_v1 import OUT, c, GRID, NAMES, gate, select
from src.dev_export import BASE


class TestConfidence(unittest.TestCase):
    def test_gate(self):
        base = np.zeros(3,int)
        proposal = (np.ones(3,int),np.array([.01,.03,.03]),np.array([0,.04,.01]))
        np.testing.assert_array_equal(gate(base,proposal,0),[0,0,1])
        np.testing.assert_array_equal(gate(base,proposal,-1),base)

    def test_selection(self):
        scores = [{name:[0.]*len(GRID) for name in NAMES} for _ in range(3)]
        self.assertEqual(select(scores)[0],'fallback')
        scores[1]['forest'][2] = .001
        self.assertEqual(select(scores),('forest',{'mix':-1,'extra':-1,'forest':2}))

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'summary.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local validation artifacts')
    def test_replay(self):
        import pandas as pd
        summary = pd.read_csv(OUT/'summary.csv',index_col=0)
        for s in c.SCENARIOS:
            f = json.loads((OUT/f'fold{s}.json').read_text())
            ids = [i for i in c.SCENARIOS if i!=s]
            scores = []
            for held in ids:
                i,j = [a for a in ids if a!=held]
                scores.append(json.loads((OUT/f'inner{i}_{j}.json').read_text())['scores'][str(held)])
            self.assertEqual(select(scores),(f['primary'],f['gates']))
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as picks:
                p = ref['profiles'].astype(float)
                np.testing.assert_array_equal(picks['primary'],picks[f['primary']])
                for key in picks.files:
                    hit = (p[np.arange(len(p))[:,None],picks[key]]>=p.max(1,keepdims=True)-3).any(1)
                    self.assertAlmostEqual(100*hit.mean(),summary.loc[key,str(s)])
