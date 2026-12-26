import json
from hashlib import sha256
import numpy as np
import pandas as pd
import pytest
from paper.internal_review.selection import HERE,OUT,table


@pytest.mark.public_evidence
def test_clocks():
    clocks=pd.read_csv(OUT/'clocks.csv')
    p=clocks[clocks.sensor.str.contains('pwr')]
    assert len(p)==16 and (p.distinct_offsets==1).all()
    assert (p[p.s==36].n==24799).all()
    np.testing.assert_array_equal(p.maximum_us,np.where(p.s==36,-655000,0))
    leads=pd.read_csv(OUT/'margins.csv')
    earlier=leads[leads.delay==19]
    assert earlier.n.sum()==60960 and earlier.margin_min_us.min()==1203707
    target=leads.query("s==36 and split=='test'").iloc[0]
    assert target.rf_lead_max_us==-153973 and target.n==5983


@pytest.mark.public_evidence
def test_receipts():
    files=list(OUT.glob('k*.json'))+list(OUT.glob('direct*.json'))
    assert len(files)==64
    for f in files:
        r=json.loads(f.read_text())
        name='direct' if f.name.startswith('direct') else 'selection'
        code=HERE.parents[1]/f'src/{name}_v5.py'
        assert sha256(code.read_bytes()).hexdigest()==r['source']
        if name=='selection':
            assert sorted(r.get('train',r.get('sources'))+[r['s']])==[36,37,38,39]
            assert r.get('min_margin',1)>=1


@pytest.mark.public_evidence
def test_replay_and_manuscript():
    assert table()==(HERE/'selection.tex').read_text()
    assert table()==(HERE.parent/'deliverables/archive/review-v8/selection.tex').read_text()


def test_widths_and_no_exterior():
    from src.selection_v5 import order_of,f11_build_action_sets
    rng=np.random.default_rng(987)
    d=rng.uniform(0,np.pi,(12,256))
    order=order_of(d,4,256)
    for k in (32,64,128):
        np.testing.assert_array_equal(order[:,:k],order_of(d,4,k))
    choices=f11_build_action_sets(order,order[:,:5],list(range(8)))
    assert (choices==order[:,None,:5]).all()


def test_selective_veto():
    from src.direct_v5 import permit
    base=np.tile(np.arange(5),(4,1))
    new=base+5
    mat=np.full((4,128,10),5.)
    mat[:,:,5:]=4.
    mat[1,0,5:]=12.
    mat[2,1::2,5:]=5.
    mat[3,1,:5]=2.
    assert permit(mat,base,new).tolist()==[True,False,False,False]


def test_retrieved_profiles_always_share_query_leaf():
    from src.direct_v5 import fit_forest,retrieve
    rng=np.random.default_rng(321)
    x=rng.normal(size=(513,7))
    model=fit_forest(x,rng.uniform(0,20,(513,8)),218)
    q=rng.normal(size=(31,7))
    ids=retrieve(model,q).reshape(len(q),64,2)
    fitted=model[0].apply(x)
    assert (fitted[ids,np.arange(64)[None,:,None]]==model[0].apply(q)[:,:,None]).all()
