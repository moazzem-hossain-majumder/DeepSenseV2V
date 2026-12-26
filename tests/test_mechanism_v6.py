from hashlib import sha256
import json
import numpy as np
import pandas as pd
import pytest
from paper.internal_review import mechanism as report


@pytest.mark.public_evidence
def test_paired_and_influence():
    out=report.OUT
    oracle,paired=report.intervals()
    pd.testing.assert_frame_equal(oracle,pd.read_csv(out/'limits.csv',index_col=0),check_names=False)
    pd.testing.assert_frame_equal(paired,pd.read_csv(out/'paired.csv'),check_dtype=False)
    for ref,file in zip(report.strata(),['strata','strata_blocks']):
        pd.testing.assert_frame_equal(ref,pd.read_csv(out/f'{file}.csv'),check_dtype=False)
    assert report.latex()==(report.HERE/'mechanism_rows.tex').read_text()
    assert report.latex()==(report.HERE.parent/'deliverables/archive/review-v8/mechanism_rows.tex').read_text()


@pytest.mark.public_evidence
def test_overlap_grid():
    for split in ['train','val']:
        raw=pd.read_csv(report.OUT/f'{split}_blocks.csv').query('method=="full64"')
        keys=['s','block','seed']
        target=raw.set_index(keys).sort_index()
        a=pd.read_csv(report.OUT/f'{split}_overlap.csv')
        grid=pd.read_csv(report.OUT/f'{split}_grid.csv')
        assert grid.groupby(['speed','distance']).ngroups==9
        for _,part in grid.groupby(['speed','distance']):
            got=part.groupby(keys).sum(numeric_only=True)
            np.testing.assert_allclose(got.hits*100/got.n,target.hit)
            np.testing.assert_allclose(got[['n','excluded','recovered']],target[['n','excluded','rescued']])
        cols=['n','excluded','recovered','hits','gps_hits','saved_db']
        actual=grid.query('speed==3 and distance==20').groupby(keys+['inside'])[cols].sum()
        expected=a.assign(inside=a.slow&a.near).groupby(keys+['inside'])[cols].sum()
        pd.testing.assert_frame_equal(actual,expected,atol=1e-7)


@pytest.mark.public_evidence
def test_sources_and_mechanism_counts():
    root=report.HERE.parents[1]
    for prefix,name,count in [('long','motion',12),('predict','predict',12),('cv','motion',4)]:
        matches=list(report.OUT.glob(prefix+'*.json'))
        assert len(matches)==count
        for path in matches:
            info=json.loads(path.read_text())
            assert info['code']==sha256((root/f'src/{name}_v6.py').read_bytes()).hexdigest()
    rows=pd.read_csv(report.OUT/'val_blocks.csv').query('method=="full64"')
    keys=['s','block','seed']
    base=rows.set_index(keys).sort_index()
    for s in range(36,40):
        data=pd.read_csv(report.OUT/f'strata{s}.csv')
        target=base.loc[s]
        for _,part in data.groupby('variable'):
            got=part.groupby(['block','seed']).sum(numeric_only=True)
            np.testing.assert_allclose(got.hits*100/got.n,target.hit)
            np.testing.assert_allclose(got[['excluded','recovered','damage']],target[['excluded','rescued','damaged']])


def test_constant_speed_and_horizon():
    from src.motion_v6 import motions,wrap,forecast
    t=np.arange(9)[None,:]*.2
    g=np.zeros((1,9,6))
    g[0,:,1]=t[0]*1e-4
    g[0,:,3]=.00015
    g[0,:,4]=.0002
    result,shift,z,vel=motions(g,t)
    expected=forecast(z[:,-1]+2.4*vel[:,-1],vel[:,-1])
    for key in ('cv','ls','turn','accel'):
        np.testing.assert_allclose(wrap(result[key]-expected),0,atol=1e-6)
    assert abs(wrap(result['kalman']-expected)[0])<.01
    assert abs(shift[0])<1e-6
    assert abs(wrap(motions(g,t,.5)[0]['cv']-result['cv'])[0])>.1


@pytest.mark.cuda
def test_restricted_and_gate():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from src.predict_v6 import restricted,gate,holdout
    rng=np.random.default_rng(218)
    cost=rng.uniform(0,30,(8,128,256))
    order=np.stack([rng.choice(256,64,replace=False) for _ in cost])
    for w in [0.,.5,1.]:
        got=restricted(cost,order,w)
        for j,m in enumerate(cost):
            u=(1-w)*15*(m<=3)+w*np.maximum(0,15-m)
            best=np.zeros(len(m))
            available=set(order[j])
            for k in got[j]:
                assert k==max(sorted(available),key=lambda a:np.maximum(best,u[:,a]).sum())
                best=np.maximum(best,u[:,k])
                available.remove(k)
    a,b=order[:,:5],order[:,5:10]
    choices=gate(cost,a,b)
    for k1,k2 in zip([0,25,50,75],[25,50,75,100]):
        assert ((choices[f'gate{k2}']==a).all(1)|(choices[f'gate{k2}']==choices[f'gate{k1}']).all(1)).all()
    mat=np.full_like(cost,12.)
    for c in holdout(mat,a).values():
        np.testing.assert_array_equal(a,c)
