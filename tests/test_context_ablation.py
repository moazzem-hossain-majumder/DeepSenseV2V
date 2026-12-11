import unittest
import json
import numpy as np
import pytest
from src.context_ablation import GROUPS, subset, select, OUT, ctx
from src.dev_export import BASE


class TestAblation(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(sorted(i for pair in GROUPS.values() for i in pair),list(range(14)))
        x = np.arange(14)[None,:]
        for name,ids in GROUPS.items():
            self.assertEqual(subset(x,name).tolist(),[[i for i in range(14) if i not in ids]])

    def test_ties(self):
        scores = {s:{name:[0.]*len(ctx.GRID) for name in GROUPS} for s in (36,37,38)}
        self.assertEqual(select(scores),('full',1500,.015))
        scores[37]['heading'][4] = .1
        self.assertEqual(select(scores),('heading',500,.005))

    @pytest.mark.local_data
    @unittest.skipUnless((OUT/'summary.csv').exists() and (BASE/'baseline_without36_unseen.npz').exists(),
                         'Requires local development artifacts')
    def test_replay(self):
        import pandas as pd
        scores = pd.read_csv(OUT/'summary.csv',index_col=0)
        for s in ctx.SCENARIOS:
            meta = json.loads((OUT/f'fold{s}.json').read_text())
            ids = [i for i in ctx.SCENARIOS if i!=s]
            self.assertEqual(ids,meta['train'])
            values = []
            for held in ids:
                a,b = [i for i in ids if i!=held]
                record = json.loads((OUT/f'inner_{a}_{b}.json').read_text())
                values.append(record['scores'][str(held)])
            best = max(((name,j) for name in GROUPS for j in range(6)),
                       key=lambda k:sum(v[k[0]][k[1]] for v in values))
            self.assertEqual((meta['selected'],meta['leaf'],meta['threshold']),(best[0],*ctx.GRID[best[1]]))
            with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref, np.load(OUT/f'choices{s}.npz') as saved:
                p = ref['profiles'].astype(float)
                for key in saved.files:
                    label = key if key in ('full','selected') else 'omit_'+key
                    ids = saved[key]
                    hit = (p[np.arange(len(p))[:,None],ids]>=p.max(1,keepdims=True)-3).any(1)
                    self.assertAlmostEqual(100*hit.mean(),scores.loc[label,str(s)])
