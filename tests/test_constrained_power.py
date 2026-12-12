import unittest
import numpy as np
import pandas as pd
import pytest
from src.constrained_power import OUT,ARMS,c,optimize


class ConstrainedChecks(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(218)
        costs = rng.integers(0,22,(6,19,256)).astype('f')
        base = np.tile(np.arange(5),(6,1))
        choices = optimize(costs,base)
        for i,p in enumerate(costs):
            before = p[:,:5].min(1)
            for name in ARMS:
                feasible = [before.sum()]
                for k in range(5):
                    keep = np.delete(p[:,:5],k,axis=1).min(1)
                    gaps = np.minimum(keep[:,None],p[:,5:])
                    ok = np.ones(251,bool)
                    if name!='free':
                        ok &= (gaps>10).sum(0)<=(before>10).sum()
                        ok &= (gaps>3).sum(0)<=(before>3).sum()-(2 if name=='strict' else 0)
                    feasible.extend(gaps.sum(0)[ok])
                pick = choices[name][i]
                self.assertEqual(len(set(pick)),5)
                self.assertEqual(p[:,pick].min(1).sum(),min(feasible))

    def test_tie(self):
        base = np.arange(5)[None,:]
        for pick in optimize(np.zeros((1,128,256)),base).values():
            np.testing.assert_array_equal(pick,base)

    @pytest.mark.local_data
    def test_replay(self):
        if not (OUT/'choices36.npz').exists():
            self.skipTest('Development choices absent')
        df = pd.read_csv(OUT/'scenarios.csv').set_index(['method','s'])
        for s in c.SCENARIOS:
            with np.load(OUT/f'choices{s}.npz') as picks,np.load(c.DEST/f'val_{s}.npz') as f:
                p = f['profiles'].astype(float)
                for name in ARMS:
                    gaps = np.stack([p.max(1)-np.take_along_axis(p,v,1).max(1) for v in picks[name]])
                    np.testing.assert_allclose([gaps.mean(),100*(gaps<=3).mean(),100*(gaps>10).mean()],
                        df.loc[(name,s),['apl','hit','severe']].to_numpy(),atol=1e-6)
