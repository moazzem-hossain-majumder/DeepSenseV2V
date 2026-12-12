import itertools

import numpy as np
import pandas as pd

from paper.internal_review.audit import exact_range, locked
from src.attention_review import split_blocks
from src.review_replay import deficit, interval
from src.review_score import decompose
from src.review_select import greedy, leaf_sample


def test_exact_empirical_bootstrap():
    data = [dict(s=s, n=n, x=x) for s in range(36,40) for n,x in [(1,-1),(3,2)]]
    a,b,n = exact_range(data,'x')
    assert n == 4**4 and a < 1.25 < b
    df = pd.DataFrame(data).assign(block=[0,1]*4)
    assert interval(df,['x']).loc['mean','x']==1.25
    assert locked()['test']['exact_ceiling'][2] == 5038848


def test_split_integrity():
    b = np.repeat([1,2,3,5,8],[30,20,30,17,3])
    mask = split_blocks(b)
    assert mask.sum()==20 and not set(b[mask]).intersection(b[~mask])


def test_set_selection():
    rng = np.random.default_rng(113)
    cost = rng.uniform(0,30,(4,7,12))
    for w in [0.,.5,1.]:
        picks = greedy(cost,w)
        for mat, ids in zip(cost,picks):
            assert len(set(ids))==5
            for j, beam in enumerate(ids):
                def score(k):
                    best = mat[:,[*ids[:j], k]].min(1)
                    return ((1-w)*15*(best<=3)+w*np.maximum(15-best,0)).sum()
                assert np.isclose(score(beam),max(map(score,range(12))))
    np.testing.assert_array_equal(greedy(np.zeros((1,3,8)),0),[[0,1,2,3,4]])


def test_supervised_sampler():
    x = np.repeat([[0.,1.],[2.,3.]],100,axis=0)
    sample = leaf_sample(x,x,x[[0,105]],42)
    assert sample.shape==(2,128)
    assert (sample[0]<100).all() and (sample[1]>=100).all()


def test_joint_removal_exhaustive():
    p = np.array(list(itertools.product([0.,-2.,-5.,-15.],repeat=5)))
    p = np.column_stack([p,np.full((len(p),2),-15.)])
    base = np.tile([0,1,2,5,6], (len(p),1))
    ids = np.tile([3,4,2,5,6], (len(p),1))
    for row in decompose(p,base,ids,36,218):
        assert row['hidden']>0 and row['joint']>row['single_sum']
        assert row['realized']==row['gain']-row['joint']+row['overlap']
        if row['utility']=='binary':
            assert row['realized']==(deficit(p,ids)<=3).sum()-(deficit(p,base)<=3).sum()
