import json
import unittest
import numpy as np
import pytest
from src.beyond64 import OUT,c,generate
from src.dev_export import BASE


class TestBeyond(unittest.TestCase):
    def test_wrap_invalid(self):
        order = ((np.arange(-31,33)+255)%256)[None,:]
        order = np.roll(order,-31,axis=1)
        base = order[:,[0,1,2,3,4]]
        opts = generate(order,base,list(range(8)))
        self.assertEqual(opts.shape,(1,124,5))
        np.testing.assert_array_equal(opts[0,75],base[0])
        self.assertTrue((np.diff(np.sort(opts.astype(int),axis=2),axis=2)>0).all())

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'summary.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local development archives')
    def test_replay(self):
        import pandas as pd
        summary = pd.read_csv(OUT/'summary.csv',index_col=0)
        stats = []
        for s in c.SCENARIOS:
            meta = json.loads((OUT/f'fold{s}.json').read_text())
            self.assertEqual(meta['train'],[i for i in c.SCENARIOS if i!=s])
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as a:
                p = ref['profiles'].astype(float)
                order = np.argsort(-ref['logits'],axis=1,kind='stable')[:,:64]
                r = np.arange(len(p))[:,None]
                good = p>=p.max(1,keepdims=True)-3
                base = good[r,a['gps']].any(1)
                excluded = ~good[r,order].any(1)
                for k in a.files:
                    ids = a[k].astype(int)
                    outside = ~(ids[:,:,None]==order[:,None,:]).any(2)
                    np.testing.assert_array_equal(outside,ids!=a['gps'])
                    self.assertTrue((outside.sum(1)<=2).all())
                    self.assertTrue((np.diff(np.sort(ids,axis=1),axis=1)>0).all())
                    self.assertFalse(outside[np.arange(len(p))%187<8].any())
                    if k=='fixed':
                        self.assertTrue(np.isin(ids[outside],meta['fixed']).all())
                    hit = good[r,ids].any(1)
                    self.assertAlmostEqual(100*hit.mean(),summary.loc[k,str(s)])
                    best = ids[np.arange(len(p)),p[r,ids].argmax(1)]
                    gains = hit&~base
                    counts = np.bincount(best[gains],minlength=256)
                    stats.append(dict(scenario=s,method=k,gains=gains.sum(),losses=(base&~hit).sum(),
                                      rescues=(excluded&hit).sum(),leading_beam=counts.argmax() if gains.any() else -1,
                                      leading_gains=counts.max()))
        df = pd.DataFrame(stats)
        for k,group in df.groupby('method'):
            self.assertEqual(group.rescues.sum(),summary.loc[k,'rescued'])
            self.assertEqual(group.gains.sum(),summary.loc[k,'gains'])
            self.assertEqual(group.losses.sum(),summary.loc[k,'losses'])
