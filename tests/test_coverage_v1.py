import unittest
import json
import numpy as np
import pytest
from src.coverage_v1 import OUT, c, targets, menu, OFFSETS
from src.dev_export import BASE


class TestCoverage(unittest.TestCase):
    def test_reward(self):
        power = np.array([[0,-2,-3,-4,-5,-6]])
        sets = np.array([[[0,1,2,3,4],[2,1,3,4,5]]])
        joint,add = targets(power,sets)
        np.testing.assert_array_equal(joint,[[1,1]])
        np.testing.assert_allclose(add,[[.6,.4]])

    def test_wrap_and_fallback(self):
        order = np.roll(np.arange(-31,33),-31)[None,:]%256
        base = [0,1,2,3,4]
        actions = menu(order,base)
        self.assertEqual(actions.shape,(1,58,5))
        np.testing.assert_array_equal(actions[0,22:],OFFSETS%256)
        narrow = menu(np.arange(64)[None,:],base)
        np.testing.assert_array_equal(narrow[0,22],base)

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'summary.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local validation artifacts')
    def test_replay(self):
        import pandas as pd
        scores = pd.read_csv(OUT/'summary.csv',index_col=0)
        diagnostics = []
        for s in c.SCENARIOS:
            f = json.loads((OUT/f'fold{s}.json').read_text())
            self.assertEqual(f['train'],[i for i in c.SCENARIOS if i!=s])
            self.assertEqual(c.GRID[np.argmax(np.mean(f['scores'],0))],(f['leaf'],f['threshold']))
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as picks:
                p = ref['profiles'].astype(float)
                order = np.argsort(-ref['logits'],axis=1,kind='stable')[:,:64]
                useful = p>=p.max(1,keepdims=True)-3
                for key in picks.files:
                    hit = useful[np.arange(len(p))[:,None],picks[key]].any(1)
                    self.assertAlmostEqual(100*hit.mean(),scores.loc[key,str(s)])
                actions = menu(order,f['base'])
                possible = useful[np.arange(len(p))[:,None,None],actions].any(2)
                extra = possible.any(1)&~possible[:,:22].any(1)
                actual = useful[np.arange(len(p))[:,None],picks['coverage']].any(1)
                diagnostics.append([s,len(p),possible[:,:22].any(1).sum(),possible.any(1).sum(),
                                    extra.sum(),(actual&extra).sum()])
        print('Scenario, n, original feasible, expanded feasible, new opportunities, recovered',diagnostics)
