from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import pytest

from paper.internal_review.followup import table, HERE, OUT


@pytest.mark.public_evidence
def test_exported_comparisons():
    assert table()==(HERE/'posthoc.tex').read_text()
    blocks=pd.read_csv(OUT/'blocks.csv')
    for split in ['lag19','matched']:
        assert blocks.query("scope==@split and method=='f14'").n.sum()==17636
    ref=pd.read_csv(OUT.parent/'review_v2/replay.csv').query("split=='test'")
    for key in ('gps','fixed','f14'):
        alt=blocks.query("scope=='all' and method==@key")
        merged=ref.merge(alt,on=['s','block','n'],validate='one_to_one')
        assert len(merged)==13
        np.testing.assert_allclose(merged[[key,key+'_db']],merged[['hit','apl']])


@pytest.mark.public_evidence
def test_current_package():
    dest=HERE.parent/'deliverables/current'
    for name in ['DeepSense-V2V-source.zip','Supplement-source.zip']:
        with ZipFile(dest/name) as f:
            assert f.testzip() is None
            for key in f.namelist():
                assert Path(key).name==key
                data=f.read(key)
                if key.endswith(('.tex','.bib')):
                    assert data.decode().splitlines()==(dest/key).read_text(encoding='utf8').splitlines()
                else:
                    assert data==(dest/key).read_bytes()
    with ZipFile(dest/'Peer-review.zip') as peer:
        assert peer.testzip() is None
        assert set(peer.namelist()) == {'DeepSense-V2V.pdf', 'supplement.pdf', 'REVIEW.md',
                                         'DeepSense-V2V-source.zip', 'Supplement-source.zip'}
        for name in peer.namelist():
            assert peer.read(name) == (dest/name).read_bytes()
    # The internal discussion manuscript and posthoc input belong to the v8 release.
    legacy=HERE.parent/'deliverables/archive/review-v8'
    assert (legacy/'DeepSense-V2V.pdf').read_bytes()==(HERE/'discussion.pdf').read_bytes()
    assert (legacy/'posthoc.tex').read_text()==table()


def test_history_scope():
    from src.gps_provenance import histories
    rows=np.arange(22)[:,None]+np.arange(0,10,2)
    seq=np.repeat([10,12],11)
    h,p=histories(rows,seq)
    assert p[11]==0
    np.testing.assert_array_equal(h[19],np.arange(11,28,2))
    assert (h[11:19,:4]>=11).all()


def test_compiled_tree_path():
    pytest.importorskip('numba')
    from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
    from src.compiled_review import pack,evaluate
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(8)
    x=rng.normal(size=(150,3)).astype('f')
    with threadpool_limits(limits=1):
        a=ExtraTreesRegressor(n_estimators=3,random_state=8).fit(x,x[:,:2])
        b=HistGradientBoostingRegressor(max_iter=3,random_state=8).fit(x,x[:,2])
        params=pack([a,b])
        actual=np.stack([evaluate(r,*params) for r in x])
        np.testing.assert_allclose(actual,np.column_stack([a.predict(x),b.predict(x)]),atol=1e-6)


@pytest.mark.cuda
def test_gpu_direct_selection():
    import torch
    from src.posthoc_v3 import gpu_greedy
    from src.review_select import greedy
    if not torch.cuda.is_available():
        pytest.skip('GPU unavailable')
    rng=np.random.default_rng(15)
    x=rng.uniform(0,30,(50,128,256)).astype('f')
    x[0]=0
    for w in (0.,.5,1.):
        np.testing.assert_array_equal(gpu_greedy(x,w),greedy(x.astype(float),w))
