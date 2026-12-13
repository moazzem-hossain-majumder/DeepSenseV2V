"""Public block-level cross-check and paired comparison table."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/'results/review_v3'
NAMES = {
    'f14':'Power-aware exchange', 'gps':'Trajectory GPS', 'fixed':'Fixed swap',
    'winner':'Winner count', 'mean256':'Mean power, 256', 'mean128':'Mean power, 128',
    'mean64':'Mean power, 64','mean32':'Mean power, 32',
    'forest_hit':'Forest, coverage','forest_mix':'Forest, mixed','forest_power':'Forest, power',
    'no_gate':'No risk gate','no_pairs':'No pairs','boost_only':'Boosted scores only',
    'trees_only':'Randomized scores only','penalty0':'Removal penalty 0',
    'penalty1':'Removal penalty 1','penalty2':'Removal penalty 2',
    'equal':'Equal weights','common':'Common settings','common_single':'Common, singles only'}


def verify():
    raw = pd.read_csv(OUT/'blocks.csv')
    reported = pd.read_csv(OUT/'results.csv')
    assert not raw.duplicated(['scope','method','s','block']).any()
    for scope,data in raw.groupby('scope'):
        rng = np.random.default_rng(218)
        keys = ['hit','apl','severe']
        names = sorted(data.method.unique())
        ref = names.index('f14')
        draws, rates = [], []
        for s,g in data.groupby('s'):
            assert g.groupby('block').n.nunique().max()==1
            n = g.groupby('block').n.first().to_numpy()
            mat = np.stack([g.pivot(index='block',columns='method',values=k).to_numpy() for k in keys],2)
            j = rng.integers(len(n),size=(4000,len(n)))
            draws.append(np.einsum('ij,ijkl->ikl',n[j],mat[j])/n[j].sum(1)[:,None,None])
            rates.append(np.average(mat,axis=0,weights=n))
        group = reported[reported.scope==scope]
        for stat in ['mean','low','high']:
            a = group[group.stat==stat].set_index('method').loc[names]
            x = np.mean(rates,0) if stat=='mean' else np.mean(draws,0)
            y = x-x[...,ref:ref+1,:]
            if stat!='mean':
                x,y = [np.percentile(z,2.5 if stat=='low' else 97.5,axis=0) for z in [x,y]]
            np.testing.assert_allclose(a[keys],x,atol=1e-8)
            np.testing.assert_allclose(a[['d_'+k for k in keys]],y,atol=1e-8)
    widths = pd.read_csv(OUT/'pools.csv')
    assert (widths.pivot(index=['s','block'],columns='k',values='excluded').diff(axis=1).iloc[:,1:]<=0).all().all()
    assert widths.groupby('k').excluded.sum().tolist()==[3659,3193,2153,0]
    timing = pd.read_csv(OUT/'timing_audit.csv').query("split=='test'")
    assert timing.late.sum()==13757 and timing.early.sum()==17636 and timing.min_margin_ms.min()>1000
    assert timing.ontime_unflagged.sum()==0
    assert pd.read_csv(OUT/'compiled.csv').n.sum()==15931
    return reported.query("scope=='all'").set_index(['method','stat'])


def table():
    data = verify()
    assert set(data.index.get_level_values(0))==set(NAMES)
    lines = []
    for name,label in NAMES.items():
        if name in ('winner','no_gate'):
            lines.append(r'\midrule')
        m,lo,hi = [data.loc[name,k] for k in ['mean','low','high']]
        vals = [label,f'{m.hit:.2f}',f'{m.apl:.3f}',f'{m.severe:.2f}']
        for k in ['d_hit','d_apl']:
            vals.append('---' if name=='f14' else f'\u0024[{lo[k]:.3f},{hi[k]:.3f}]\u0024')
        lines.append(' & '.join(vals)+r' \\')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    (HERE/'posthoc.tex').write_text(table())
