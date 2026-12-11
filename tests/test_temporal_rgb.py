import unittest
import numpy as np
import pytest
from src.temporal_rgb import describe, augment, OUT, c
from src.dev_export import BASE


class TestTemporalRGB(unittest.TestCase):
    def test_view_and_time(self):
        a = np.zeros((1,9,2,4,2),dtype='f')
        a[...,0] = 1
        a[:,-1,1] = [0,1]
        temporal,static = describe(a)
        np.testing.assert_allclose(temporal[0,0],0)
        self.assertAlmostEqual(temporal[0,1,0],1/8)
        self.assertAlmostEqual(temporal[0,1,3],1)
        np.testing.assert_array_equal(static,describe(a[:,::-1])[1])

    def test_permutation(self):
        x = np.arange(50)[:,None]
        t = np.broadcast_to(x[:,:,None],(50,2,6))
        train = augment(x,(t,t),36,True)
        val = augment(x,(t,t),36,False)
        np.testing.assert_array_equal(val['permuted'],val['both'])
        np.testing.assert_array_equal(train['permuted'][:,1],train['permuted'][:,7])
        np.testing.assert_array_equal(np.sort(train['permuted'][:,1]),x[:,0])
        self.assertFalse(np.array_equal(train['permuted'],train['both']))

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'all.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local validation artifacts')
    def test_replay(self):
        import pandas as pd
        for scope,skip in [('all',0),('eligible',8)]:
            summary = pd.read_csv(OUT/f'{scope}.csv',index_col=0)
            for s in c.SCENARIOS:
                with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as picks:
                    p = ref['profiles'].astype(float)
                    pos = np.arange(len(p))%187
                    for name in picks.files:
                        ids = picks[name]
                        np.testing.assert_array_equal(ids[pos<8],picks['gps'][pos<8])
                        hit = (p[np.arange(len(p))[:,None],ids]>=p.max(1,keepdims=True)-3).any(1)
                        self.assertAlmostEqual(100*hit[pos>=skip].mean(),summary.loc[name,str(s)])
