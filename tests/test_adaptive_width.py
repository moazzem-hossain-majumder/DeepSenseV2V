import unittest
import json
import numpy as np
import pytest
from src.adaptive_width import search, OUT, SCENARIOS, WIDTHS
from src.dev_export import DEST, BASE


class TestAdaptiveWidth(unittest.TestCase):
    def test_wide_and_ties(self):
        mask = np.zeros((6,64),bool)
        mask[np.arange(5),[0,1,2,3,55]] = True
        result = search(mask,range(5))
        self.assertEqual([v['hits'] for v in result.values()],[4,4,4,5])
        self.assertEqual(result['48']['width'],20)
        self.assertEqual(result['64']['width'],64)

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'blocks.csv').exists() and (DEST/'val_36.npz').exists(),
                         'Requires local development artifacts')
    def test_independent_speed_replay(self):
        import pandas as pd
        rows = pd.read_csv(OUT/'blocks.csv').query("method=='speed_adaptive'")
        for s in SCENARIOS:
            fold = json.loads((OUT/f'fold{s}.json').read_text())['fold']
            gate = fold['gates']['speed']
            with np.load(DEST/f'val_{s}.npz') as data:
                t,g,b = data['times'],data['gps'],data['blocks']
            dt = t-t.mean(1,keepdims=True)
            disp = np.deg2rad(g[:,:,:2]-g[:,-1:,:2])*6371000
            disp[:,:,1] *= np.cos(np.deg2rad(g[:,-1:,0]))
            v = (disp*dt[:,:,None]).sum(1)/(dt**2).sum(1)[:,None]
            bins = np.digitize(np.linalg.norm(v,axis=1).astype('f'),gate['cuts'])
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as saved:
                ranks = np.argsort(-saved['logits'],kind='stable',axis=1)
                power = saved['profiles']
            success = np.zeros(len(b),bool)
            for i,group in enumerate(gate['groups']):
                ids = group['policies']['64']['ranks']
                self.assertEqual(len(set(ids)),5)
                m = np.flatnonzero(bins==i)
                chosen = ranks[m][:,ids]
                success[m] = power[m[:,None],chosen].max(1)>=power[m].max(1)-3
            for row in rows[rows.scenario==s].itertuples():
                self.assertEqual(row.hits,success[b==row.block].sum())
