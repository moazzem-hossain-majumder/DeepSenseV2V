import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.render_published_controls import ROOT, TABLE, render

OUT = ROOT/'results/published_controls_v1'


@pytest.mark.synthetic
def test_linear_mean_and_neighbor_votes():
    from src.published_controls import decisions
    db = np.full((128,256),-100.)
    db[:,8] = -4
    db[:60,7] = 0
    a = decisions(db,np.arange(128)[None])
    assert db.mean(0).argmax()==8 and a['avgpow'][0,0]==7
    assert a['knn128'].tolist()==[[8,7,0,1,2]]
    assert a['knn16'].tolist()==[[7,0,1,2,3]]
    assert a['sparse128'].item() and a['sparse16'].item()


@pytest.mark.synthetic
def test_counterexamples():
    p = np.array([.17]*5+[.15])
    gaps = np.full((6,6),15.)
    gaps[:5,:5] = .2
    np.fill_diagonal(gaps,0.)
    loss = np.array([gaps[:,s].min(1) for s in combinations(range(6),5)])
    np.testing.assert_allclose(loss@p,[2.25]+[.034]*5)
    np.testing.assert_allclose((loss==0)@p,[.85]+[.83]*5)
    scores = np.array([15,15,0,0,0])
    assert all(np.delete(scores,i).max()==15 for i in (0,1))
    assert np.delete(scores,[0,1]).max()==0


@pytest.mark.public_evidence
def test_public_replication():
    assert TABLE.read_text(encoding='utf8')==render()
    meta = json.loads((OUT/'freeze.json').read_text())
    for s,d in meta.items():
        assert set(d['train'])==set(range(36,40))-{int(s)}
    for scope,n in [('all',16643),('eligible',15931)]:
        blocks = pd.read_csv(OUT/'blocks.csv').query('scope==@scope')
        target = pd.read_csv(OUT/f'{scope}.csv').set_index('method')
        for method,g in blocks.groupby('method'):
            assert len(g)==11 and g.n.sum()==n
            for k in ['apl','hit','exact','severe']:
                macro = np.mean([np.average(h[k],weights=h.n) for _,h in g.groupby('s')])
                assert macro==pytest.approx(target.loc[method,k])


@pytest.mark.local_data
def test_development_replay():
    from src.published_controls import c, F14, SEEDS
    meta = json.loads((OUT/'freeze.json').read_text())
    blocks = pd.read_csv(OUT/'blocks.csv')
    for s in c.SCENARIOS:
        path = OUT/f'choices{s}.npz'
        assert c.digest(path)==meta[str(s)]['sha256']
        with np.load(c.DEST/f'val_{s}.npz') as f:
            p,b = f['profiles'],f['blocks']
        with np.load(path) as f:
            choices = {k:f[k][None] for k in f.files}
        choices['f14'] = np.stack([np.load(F14/f'choices{s}_seed{sd}.npz')['primary'] for sd in SEEDS])
        for name,ids in choices.items():
            assert ids.shape[1:]==(len(p),5) and ids.min()>=0 and ids.max()<256
            assert np.all(np.diff(np.sort(ids.astype(int),axis=-1),axis=-1)>0)
            gap = p.max(1)-np.take_along_axis(p[None],ids,axis=2).max(2)
            for row in blocks.query('s==@s and method==@name').itertuples():
                m = b==row.block
                if row.scope=='eligible':
                    m &= np.arange(len(p))%187>=8
                a = gap[:,m]
                assert m.sum()==row.n
                np.testing.assert_allclose([a.mean(dtype=float),100*(a<=3).mean(),100*(a==0).mean(),100*(a>10).mean()],
                                           [row.apl,row.hit,row.exact,row.severe])
