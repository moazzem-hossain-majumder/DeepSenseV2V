"""Score the complete frozen grid on previously explored development blocks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.joint_risk_v4 import OUT,CACHE,c,SEEDS,check
from src.review_replay import interval,deficit

KEYS = ['hit','apl','severe','local_hit','local_apl','local_severe','violations','changed']


def rows():
    for s in c.SCENARIOS:
        for lag in [0,19]:
            receipt = json.loads((OUT/f'fold{s}_{lag}.json').read_text())
            check(Path(__file__).with_name('joint_risk_v4.py'),receipt['source'])
            check(CACHE/f'fold{s}_{lag}.npz',receipt['sha256'])
            refit = json.loads((OUT/f'refit{s}_{lag}.json').read_text())
            check(Path(__file__).with_name('refit_joint_v4.py'),refit['source'])
            check(CACHE/f'refit{s}_{lag}.npz',refit['sha256'])
    for s in c.SCENARIOS:
        path = c.DEST/f'val_{s}.npz'
        check(path,path.with_suffix('.sha256').read_text().strip())
        with np.load(path) as f:
            p,b = f['profiles'],f['blocks']
        for lag in [0,19]:
            with np.load(CACHE/f'fold{s}_{lag}.npz') as f:
                target = f['target']
                assert np.array_equal(target,np.flatnonzero(np.arange(len(b))%187>=27))
                np.testing.assert_array_equal(f['blocks'],b[target])
                with np.load(CACHE/f'refit{s}_{lag}.npz') as fitted:
                    extra = {('refit' if k=='refit' else 'refit_'+k):fitted[k] for k in fitted.files}
                for k in [*f.files,*extra]:
                    if k in ('target','blocks') or (lag and k=='nominal_stale'):
                        continue
                    seed,method,base = 0,k,'base'
                    if k.startswith('f14_'):
                        seed = int(k.split('_')[1])
                        base = f'f14_{seed}'
                        method = k.replace(base,'f14')
                        assert seed in SEEDS
                    if k in extra:
                        base = 'refit'
                        seed = 218
                    a = extra[k] if k in extra else f[k]
                    ids = a[:,:5].astype(int)
                    np.testing.assert_array_equal(a[:,:5],ids)
                    d = deficit(p[target],ids)
                    change = (ids!=(extra[base] if k in extra else f[base])).sum(1)
                    metrics = np.column_stack((100.*(d<=3),d,100.*(d>10)))
                    local = np.full((len(a),4),np.nan)
                    if a.shape[1]>5:
                        limit = k.split('_')[-1]
                        assert change.max() <= (1 if 'single' in k else 2)
                        local[:,:3] = a[:,[6,5,7]]*[-100/128,1,100/128]
                        if limit.isnumeric():
                            bad = (a[:,6]>int(limit))|(a[:,7]>0)
                            local[:,3] = 100*bad
                            if 'factor' not in k:
                                assert not bad.any()
                            if 'joint' in k or 'single' in k:
                                assert a[:,5].max()<1e-8
                    for block in np.unique(b[target]):
                        m = b[target]==block
                        v = np.r_[metrics[m].mean(0),local[m].mean(0),100*(change[m]>0).mean()]
                        yield dict(s=s,block=block,lag=lag,method=method,seed=seed,n=m.sum(),**dict(zip(KEYS,v)))


def contrast(g,ref):
    a = g.set_index(['s','block']).sort_index()
    b = ref.set_index(['s','block']).sort_index()
    assert a.n.equals(b.n)
    diff = ['d_hit','d_apl','d_severe']
    a[diff] = a[KEYS[:3]]-b[KEYS[:3]]
    return interval(a.reset_index(),KEYS+diff)


def main():
    raw = pd.DataFrame(rows())
    blocks = raw.groupby(['lag','method','s','block','n'],as_index=False)[KEYS].mean()
    comparisons = []
    for (lag,method),g in blocks.groupby(['lag','method']):
        assert len(g)==11 and g.n.sum()==14240
        if method.startswith('f14_'):
            refs = [(0,'f14')]
        elif method.startswith('refit_'):
            refs = [(lag,'refit')]
        else:
            refs = [(lag,'base')]
        if 'joint_' in method:
            refs.extend((lag,method.replace('joint',k)) for k in ['factor','single'])
        if lag and method!='f14':
            refs.append((0,method))
            if method=='base':
                refs.append((0,'nominal_stale'))
        for other,name in refs:
            ref = blocks[(blocks.lag==other)&(blocks.method==name)]
            comparisons.append(contrast(g,ref).assign(lag=lag,method=method,ref_lag=other,ref=name))
    raw.to_csv(OUT/'blocks.csv',index=False)
    pd.concat(comparisons).to_csv(OUT/'contrasts.csv',index_label='stat')
    print('Validated',len(raw),'block-seed rows')


if __name__=='__main__':
    main()
