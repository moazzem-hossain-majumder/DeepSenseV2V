"""Cross-check the internal research draft against public aggregates."""
import re
import pandas as pd
import pytest
from paper.internal_review.evidence import bounds, HERE, RESULTS

pytestmark = pytest.mark.public_evidence


def test_fixed_pool_ceiling():
    a = bounds()
    pd.testing.assert_frame_equal(a,pd.read_csv(HERE/'ceiling.csv',index_col=0),rtol=0,atol=1e-7)
    assert a.n_windows.sum()==19631 and a.excluded.sum()==3193
    assert a.gps_hits.sum()==15637 and a.max_extra.sum()==801
    hits = a.filter(like='f14_hits_').sum()
    assert (hits-a.gps_hits.sum()).tolist()==[888,896,919]
    assert hits.mean()-a.ceiling_hits.sum()==100
    assert a.ceiling_pct.mean()==pytest.approx(83.84164815)
    assert a.difference_pp.mean()==pytest.approx(.26462154)
    assert a.index[a.difference_pp<0].tolist()==[37]


def test_block_figure_and_sources():
    df = pd.read_csv(RESULTS/'final_audit/per_block_locked_test.csv')
    source = df[df.method=='f14_power_aware_f11'].reset_index(drop=True)
    subset = pd.read_csv(HERE/'block_evidence.csv')
    pd.testing.assert_frame_equal(source[subset.columns],subset)
    assert len(subset)==13
    assert ((subset.delta_apl_vs_gps< -1e-7)&(subset.delta_3db_vs_gps>1e-7)).sum()==9
    tex = (HERE/'research.tex').read_text(encoding='utf8')
    bib = (HERE/'references.bib').read_text(encoding='utf8')
    keys = {k for group in re.findall(r'\\cite\{([^}]+)\}',tex) for k in group.split(',')}
    assert keys and keys<=set(re.findall(r'@\w+\{([^,]+),',bib))
    assert 'AI-generated internal research draft' in tex
    for name in ('blocks','ceiling','stress','research'):
        assert (HERE/(name+'.pdf')).read_bytes().startswith(b'%PDF')


def test_public_comparison_and_receipts():
    from paper.internal_review.audit import development, locked
    from paper.internal_review.controls import table
    assert development()==dict(methods=10,runs=24)
    report = locked()
    assert report['test']['exact_ceiling'][:2]==pytest.approx([-2.37769276,1.91495577])
    assert (HERE/'controls.tex').read_text()==table()
    assert '[-2.46,1.87]' in (HERE/'research.tex').read_text(encoding='utf8')
