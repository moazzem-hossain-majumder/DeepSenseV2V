"""Paired validation, averaging seeds before resampling recording blocks."""
import json
import numpy as np
import pandas as pd
from src.constrained_power import OUT,SEEDS,ARMS,F14,c,query
from src.power_neighbors import features,load_val_context,OUT as PREVIOUS


def main():
    for s in c.SCENARIOS:
        receipt = json.loads((OUT/f'choices{s}.json').read_text())
        assert receipt['sha256']==c.digest(OUT/f'choices{s}.npz')
        assert all(c.digest(c.ROOT/k)==v for k,v in receipt['files'].items())
    rows = []
    for s in c.SCENARIOS:
        val = load_val_context(s)
        ix,x = query(s,val['config']['offset'])
        np.testing.assert_array_equal(ix,val['ix'])
        np.testing.assert_allclose(x,features(val['x_long'],val['order'][ix]),atol=1e-6)
        p,b = val['p'],val['blocks']
        with np.load(OUT/f'choices{s}.npz') as f:
            picks = {k:f[k] for k in ARMS}
        picks['f14'] = np.stack([np.load(F14/f'choices{s}_seed{sd}.npz')['primary'] for sd in SEEDS])
        picks['direct'] = np.load(PREVIOUS/f'choices{s}.npz')['direct'][None]
        for k,ids in picks.items():
            assert ids.shape[1:]==(len(p),5) and ids.min()>=0 and ids.max()<256
            assert (np.diff(np.sort(ids.astype(int),axis=2),axis=2)>0).all()
            if k in ARMS:
                change = (ids!=picks['f14']).sum(2)
                assert change.max()<=1 and not change[:,np.arange(len(p))%187<8].any()
            gap = p.max(1)[None,:]-p[np.arange(len(p))[None,:,None],ids].max(2)
            for block in np.unique(b):
                m = b==block
                a = gap[:,m]
                rows.append(dict(s=s,block=block,method=k,n=m.sum(),apl=a.mean(dtype='d'),
                                 hit=100*(a<=3).mean(),severe=100*(a>10).mean(),
                                 switched=100*change[:,m].mean() if k in ARMS else np.nan))
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    keys = ['apl','hit','severe','switched']
    rng = np.random.default_rng(218)
    rates,draws = [],[]
    for s,g in blocks.groupby('s'):
        n = g.groupby('block').n.first().to_numpy()
        j = rng.integers(len(n),size=(4000,len(n)))
        cube = np.stack([g.pivot(index='block',columns='method',values=k).to_numpy() for k in keys],2)
        names = sorted(g.method.unique())
        rates.append(pd.DataFrame(np.average(cube,axis=0,weights=n),index=names,columns=keys).assign(s=s))
        draws.append((cube[j]*n[j,None,None]).sum(1)/n[j].sum(1)[:,None,None])
    df = pd.concat(rates)
    df.index.name = 'method'
    df.to_csv(OUT/'scenarios.csv')
    out = df.groupby(level=0)[keys].mean()
    np.testing.assert_allclose(out.loc['f14',keys[:3]],[1.95486125,90.502353,5.14266747],atol=1e-6)
    sample = np.mean(draws,0)
    for i,k in enumerate(keys[:3]):
        delta = sample[:,:,i]-sample[:,[names.index('f14')],i]
        out[[k+'_lo',k+'_hi']] = np.percentile(delta,[2.5,97.5],axis=0).T
        for s in c.SCENARIOS:
            values = df[df.s!=s].groupby(level=0)[k].mean()
            out[f'{k}_delta_without{s}'] = values-values.loc['f14']
    out.to_csv(OUT/'summary.csv')
    print(out.iloc[:,:10].round(5).to_string())
    print(df.loc[['constrained','f14']].round(4).to_string())


if __name__=='__main__':
    main()
