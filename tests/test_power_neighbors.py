import unittest
import numpy as np
import pytest
from src.power_neighbors import greedy,exchange,OUT,c


class PowerChecks(unittest.TestCase):
    def test_action_quality(self):
        rng = np.random.default_rng(218)
        cost = rng.uniform(0,30,(5,11,256)).astype('f')
        base = np.tile(np.arange(5),(5,1))
        a = exchange(cost,base)
        for i,row in enumerate(a):
            scores = cost[i]
            self.assertEqual(len(set(row)),5)
            self.assertLessEqual((row!=base[i]).sum(),1)
            expected = min(np.minimum(scores[:,np.delete(base[i],j)].min(1)[:,None],scores).mean(0).min() for j in range(5))
            self.assertAlmostEqual(scores[:,row].min(1).mean(),expected,places=5)
        self.assertTrue((np.diff(np.sort(greedy(cost)),axis=1)>0).all())

    @pytest.mark.local_data
    def test_replay(self):
        import pandas as pd
        if not (OUT/'choices36.npz').exists():
            self.skipTest('Local validation choices required')
        summary = pd.read_csv(OUT/'scenarios.csv').set_index(['method','s'])
        for s in c.SCENARIOS:
            with np.load(OUT/f'choices{s}.npz') as a,np.load(c.DEST/f'val_{s}.npz') as f:
                p = f['profiles'].astype(float)
                warm = np.arange(len(p))%187<8
                for k in a.files:
                    ids = a[k]
                    np.testing.assert_array_equal(ids[warm],a['gps'][warm])
                    self.assertTrue((np.diff(np.sort(ids,axis=1),axis=1)>0).all())
                    gap = p.max(1)-p[np.arange(len(p))[:,None],ids].max(1)
                    self.assertAlmostEqual(gap.mean(),summary.loc[(k,s),'apl'],places=5)
                    self.assertAlmostEqual(100*(gap<=3).mean(),summary.loc[(k,s),'hit'])
