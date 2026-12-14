from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/feedback_v8'


def test_expected():
    import torch
    from src.feedback_v8 import expected
    from itertools import product
    p=torch.rand(2,5,3,dtype=torch.double).softmax(-1)
    u=torch.tensor([[0.,.3,1.],[.7,.1,.1]],dtype=torch.double)
    truth=sum(u[:,list(a)].max(1).values*p[:,range(5),list(a)].prod(1)
              for a in product(range(3),repeat=5))
    torch.testing.assert_close(expected(p,u),truth)


def test_feedback():
    from src.replay_v8 import track
    rng=np.random.default_rng(7)
    p=rng.normal(size=(187,256))
    d=dict(p=p,ix=np.arange(27,187),starts=np.array([0]),lengths=np.array([187]))
    init=np.arange(5)
    for mode in ('cold','particle','warm'):
        base=track(d,24,init,mode)
        other=track(dict(d,p=np.where(np.arange(187)[:,None]>60,-p,p)),24,init,mode)
        np.testing.assert_array_equal(base[:58],other[:58])
        assert (np.diff(np.sort(base,axis=1))>0).all()
    changed=p.copy()
    changed[:24,5:]+=1e6
    for mode in ('cold','particle'):
        np.testing.assert_array_equal(track(d,24,init,mode),track(dict(d,p=changed),24,init,mode))


@pytest.mark.public_evidence
def test_scores():
    choice=json.loads((OUT/'choice.json').read_text())
    for key,value in choice['code'].items():
        assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==value
    assert hashlib.sha256((OUT/'train_blocks.csv').read_bytes()).hexdigest()==choice['blocks']
    for split in ['train','test']:
        raw=pd.read_csv(OUT/f'{split}_blocks.csv')
        assert not raw.duplicated(['s','block','method','seed','group']).any()
        assert (raw.query('group=="all"').groupby(['method','seed']).n.sum()==
                (46720 if split=='train' else 16796)).all()
        metrics=['hit','loss','severe','score']
        keys=['group','method','s','seed']
        m=raw[metrics].mul(raw.n,axis=0).groupby([raw[k] for k in keys]).sum().div(raw.groupby(keys).n.sum(),axis=0)
        avg=m.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
        target=pd.read_csv(OUT/f'{split}_summary.csv',index_col=[0,1])
        np.testing.assert_allclose(avg,target[metrics],atol=1e-7)
        if split=='train':
            order=avg.loc['all'].sort_values(['score','loss'],ascending=[False,True]).index
            assert choice['selected']==next(k for k in order if not k.startswith('warm') and
                                      (not k[-1].isdigit() or k.endswith('24')))
    from src.inference_v8 import paired
    pd.testing.assert_frame_equal(paired(raw,choice['selected']),pd.read_csv(OUT/'paired.csv'),atol=1e-7)
    ext=pd.read_csv(OUT/'external.csv').set_index('method')
    assert (ext.coverage<=ext.loc['ceiling','coverage']+1e-6).loc[['cover_pool','power_pool']].all()
    assert (ext.n==2239).all()
