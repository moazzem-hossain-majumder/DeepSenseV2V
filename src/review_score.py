"""Development-only evaluation, separated from training and stopping."""
import json

import numpy as np
import pandas as pd

from src.constrained_power import F14, SEEDS, c
from src.power_neighbors import load_val_context
from src.review_replay import OUT, ROOT, deficit, interval, check
from src.review_select import CACHE


def read(name, source):
    rec = json.loads((OUT/f'{name}.json').read_text())
    check(ROOT/f'src/{source}.py', rec['source'])
    check(CACHE/f'{name}.npz', rec['sha256'])
    return np.load(CACHE/f'{name}.npz')


def choices(s):
    with np.load(ROOT/f'results/power_neighbors_v1/choices{s}.npz') as data:
        yield 'greedy30', 0, data['direct']
    for seed in (0, *SEEDS):
        with read(f'sets_{s}_{seed}', 'review_select') as data:
            for k in ('hit','mix','power'):
                yield ('forest_' if seed else 'knn_')+k, seed, data[k]
        if seed:
            path = F14/f'choices{s}_seed{seed}.npz'
            receipt = json.loads((ROOT/f'results/robust_swap_v1/choices{s}.json').read_text())
            check(path, receipt['files'][path.relative_to(ROOT).as_posix()])
            with np.load(path) as data:
                yield 'f14', seed, data['primary']
            for arm in ('ce','rank'):
                with read(f'{arm}_{s}_{seed}', 'attention_review') as data:
                    yield arm, seed, data['picks']


def aggregate(raw):
    keys = ['hit','apl','severe']
    assert not raw.duplicated(['s','block','method','seed']).any()
    blocks = raw.groupby(['method','s','block','n'], as_index=False)[keys].mean()
    f14 = blocks[blocks.method=='f14'].set_index(['s','block'])
    out = []
    for method, g in blocks.groupby('method'):
        a = g.set_index(['s','block'])
        assert a.index.equals(f14.index) and a.n.equals(f14.n)
        a[['delta_'+k for k in keys]] = a[keys]-f14[keys]
        summary = interval(a.reset_index(), keys+['delta_'+k for k in keys])
        out.append(summary.assign(method=method))
    return pd.concat(out)


def decompose(p, base, ids, s, seed):
    """Split realized utility change into addition, joint removal and overlap."""
    changed = base != ids
    assert changed.sum(1).max() <= 2
    rows = []
    for k in (1,2):
        use = changed.sum(1)==k
        if not use.any():
            continue
        old = np.take_along_axis(p[use],base[use],1)
        new = np.take_along_axis(p[use],ids[use],1)
        peak = p[use].max(1,keepdims=True)
        mask = changed[use]
        for key in ('binary','capped'):
            def utility(x):
                gap = peak-x
                return (gap<=3).astype(float) if key=='binary' else np.maximum(15.-gap,0).astype(float)
            a, b = utility(old), utility(new)
            u = a.max(1)
            v = np.where(mask,b,0).max(1)
            loss = u-np.where(mask,0,a).max(1)
            separate = sum((u-np.delete(a,j,1).max(1))*mask[:,j] for j in range(5))
            gain = np.maximum(v-u,0)
            overlap = np.minimum(loss,np.maximum(v-u+loss,0))
            actual = b.max(1)-u
            np.testing.assert_allclose(actual, gain-loss+overlap, atol=1e-6)
            assert (loss>=separate-1e-6).all()
            rows.append(dict(s=s,seed=seed,swaps=k,utility=key,n=len(u),
                             hidden=int((loss>separate+1e-6).sum()),gain=gain.sum(),
                             joint=loss.sum(),single_sum=separate.sum(),overlap=overlap.sum(),
                             realized=actual.sum()))
    return rows


def main():
    rows, components = [], []
    for s in c.SCENARIOS:
        val = load_val_context(s)
        p, b = val['p'], val['blocks']
        warm = np.arange(len(p))%187 < 8
        for method, seed, ids in choices(s):
            np.testing.assert_array_equal(ids[warm], val['gps_base'][warm])
            d = deficit(p, ids)
            if method == 'f14':
                components.extend(decompose(p,val['gps_base'],ids,s,seed))
            for block in np.unique(b):
                a = d[b==block]
                rows.append(dict(s=s,block=block,method=method,seed=seed,n=len(a),
                                 hit=100*(a<=3).mean(),apl=a.mean(dtype=float),severe=100*(a>10).mean()))
    raw = pd.DataFrame(rows)
    by_seed = []
    for (method,seed), g in raw.groupby(['method','seed']):
        assert g.n.sum()==16643 and len(g)==11
        by_seed.append(interval(g,['hit','apl','severe']).loc[['mean']].assign(method=method, seed=seed))
    out = aggregate(raw)
    means = out.loc['mean'].set_index('method')
    np.testing.assert_allclose(means.loc['f14',['hit','apl']],[90.50235296,1.95486125],atol=1e-6)
    raw.to_csv(OUT/'development_blocks.csv',index=False)
    pd.DataFrame(components).to_csv(OUT/'exchange.csv',index=False)
    pd.concat(by_seed).to_csv(OUT/'development_seeds.csv',index=False)
    out.to_csv(OUT/'development.csv',index_label='stat')
    print(means.round(4).to_string())


if __name__ == '__main__':
    main()
