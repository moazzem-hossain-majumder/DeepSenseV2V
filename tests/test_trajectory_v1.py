import unittest
import numpy as np
import pytest
from src.trajectory_v1 import c, OUT, LENGTHS, histories, trajectory
from src.dev_export import BASE


class TestTrajectory(unittest.TestCase):
    def test_sequence_boundary_and_history(self):
        rows = np.arange(374)[:,None]+np.arange(0,9,2)
        g = np.repeat(rows[:,:,None],6,axis=2)
        for k in LENGTHS:
            ix,a,t = histories(g,rows*.1,rows,k)
            self.assertEqual(len(ix),2*(187-2*(k-5)))
            np.testing.assert_array_equal(a[:,:,0],rows[ix,-1:]-np.arange(k-1,-1,-1)*2)
            np.testing.assert_array_equal(a[:,-5:],g[ix])
            self.assertTrue(np.all(t[:,-1]==rows[ix,-1]*.1))
            self.assertEqual(ix[len(ix)//2],187+2*(k-5))

    def test_straight_motion(self):
        t = np.arange(13)[None,:]*.2
        g = np.zeros((1,13,6))
        g[:,:,0] = t*.0001
        g[:,:,3] = t*.00008
        g[:,:,4] = .0002
        _,shift = trajectory(g,t)
        np.testing.assert_allclose(shift,0,atol=1e-9)

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'all.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local validation choices')
    def test_replay(self):
        import pandas as pd
        for scope,skip in [('all',0),('common',32)]:
            summary = pd.read_csv(OUT/f'{scope}.csv',index_col=0)
            for s in c.SCENARIOS:
                with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as picks:
                    p = ref['profiles'].astype(float)
                    pos = np.arange(len(p))%187
                    for name in picks.files:
                        ids = picks[name]
                        if name!='baseline':
                            early = pos<2*(int(name.split('_')[1])-5)
                            np.testing.assert_array_equal(ids[early],picks['baseline'][early])
                        hit = (p[np.arange(len(p))[:,None],ids]>=p.max(1,keepdims=True)-3).any(1)
                        self.assertAlmostEqual(100*hit[pos>=skip].mean(),summary.loc[name,str(s)])
