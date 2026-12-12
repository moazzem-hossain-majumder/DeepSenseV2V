import json
import numpy as np
import pandas as pd
import pytest
import torch
from src.robust_swap_v1 import optimize, OUT
from src.gps_attention_v1 import pair_loss, tokens


@pytest.mark.synthetic
def test_exact_enumeration():
    cost = np.random.default_rng(37).uniform(0,20,(4,8,13))
    base = np.tile(np.arange(5),(4,1))
    actual = optimize(cost,base)
    for i,d in enumerate(cost):
        old = d[:,:5].min(1)
        for method,ids in actual.items():
            best,choice = 0,base[i]
            for slot in range(5):
                for beam in range(5,13):
                    a = base[i].copy()
                    a[slot] = beam
                    new = d[:,a].min(1)
                    if method!='capped' and any(((old<=v)&(new>v)).any() for v in [3,10]):
                        continue
                    g = (old.clip(max=15)-new.clip(max=15)).mean()
                    if method=='robust':
                        g = .98*g-.30
                    if g>best:
                        best,choice = g,a
            np.testing.assert_array_equal(ids[i],choice)


@pytest.mark.synthetic
def test_abstention_and_strict_thresholds():
    base = np.arange(5)[None]
    cost = np.full((1,6,6),20.)
    cost[0,:,:5] = 2
    cost[0,:,5] = 1.8
    result = optimize(cost,base)
    assert 5 in result['veto']
    np.testing.assert_array_equal(result['robust'],base)
    for limit in [3,10]:
        cost.fill(20)
        np.fill_diagonal(cost[0],limit)
        np.testing.assert_array_equal(optimize(cost,base)['capped'],base)
        cost[0,5,5] = 0  # Strict gain, at the expense of one protected history.
        assert 5 in optimize(cost,base)['capped']
        np.testing.assert_array_equal(optimize(cost,base)['veto'],base)


@pytest.mark.synthetic
def test_attention_inputs_and_ranking():
    p = torch.arange(256)[None].float()
    assert pair_loss(p,p)<pair_loss(-p,p)
    assert pair_loss(p,p*0)==0
    assert np.isfinite(tokens(np.zeros((3,9,6)))).all()


@pytest.mark.public_evidence
def test_macro_results():
    from src.render_robust_swap import render, TABLE
    assert TABLE.read_text(encoding='utf8')==render()
    blocks = pd.read_csv(OUT/'blocks.csv')
    summary = pd.read_csv(OUT/'summary.csv',index_col=0)
    for name,g in blocks.groupby('method'):
        assert len(g)==11 and g.n.sum()==16643
        for key in ['hit','apl','exact','severe','capped']:
            value = np.mean([np.average(q[key],weights=q.n) for _,q in g.groupby('s')])
            assert summary.loc[name,key]==pytest.approx(value)
    for name in ('veto','guard_only','capped','robust'):
        a = summary.loc[name]
        assert a.hit-summary.loc['f14','hit']==pytest.approx(a.gained-a.lost)
    for name in ('rank','ce'):
        for s in range(36,40):
            assert len(json.loads((OUT/f'{name}{s}.json').read_text())['loss'])==4
    audit = json.loads((OUT/'simulation.json').read_text())
    assert sum(a['recorded_within_rounding'] for a in audit['exports'].values())==600
