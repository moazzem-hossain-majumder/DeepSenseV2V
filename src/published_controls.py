"""Adapt two published selection rules to the existing training-only GPS library."""
import json
import numpy as np
from src.constrained_power import library, query, c, F14, SEEDS
from src import trajectory_v1 as tr

OUT = c.ROOT/'results/published_controls_v1'


def decisions(db,indices):
    winners = db.argmax(1)
    power = np.power(10.,db.astype(float)/10)
    def top(a):
        return np.argsort(-a,axis=1,kind='stable')[:,:5]
    result = {'avgpow':top(power[indices].mean(1))}
    for k in (16,128):
        votes = np.zeros((len(indices),256),dtype=int)
        np.add.at(votes,(np.arange(len(indices))[:,None],winners[indices[:,:k]]),1)
        result[f'knn{k}'] = top(votes)
        result[f'sparse{k}'] = (votes>0).sum(1)<5
    return result


def predict(s):
    train = [i for i in c.SCENARIOS if i!=s]
    offset,scaler,search,_ = library(s)
    db = np.concatenate([c.train(i)[2][np.arange(len(c.train(i)[2]))%187>=8] for i in train])
    ix,x = query(s,offset)
    distances,idx = search.kneighbors(scaler.transform(x))
    assert len(db)==search.n_samples_fit_ and np.all(np.diff(distances,axis=1)>=0)
    with np.load(tr.OUT/f'choices{s}.npz') as f:
        base = f['shift_9']
    parts = [decisions(db,j) for j in np.array_split(idx,1+len(idx)//128)]
    picks = {'gps':base}
    meta = dict(train=train,n=len(db),eligible=len(ix))
    for k in parts[0]:
        values = np.concatenate([a[k] for a in parts])
        if k.startswith('sparse'):
            meta[k] = int(values.sum())
        else:
            picks[k] = base.copy()
            picks[k][ix] = values
    path = OUT/f'choices{s}.npz'
    np.savez(path,**picks)
    meta['sha256'] = c.digest(path)
    return meta


def score():
    import pandas as pd
    records = json.loads((OUT/'freeze.json').read_text())
    rng = np.random.default_rng(218)
    rows = []
    for s in c.SCENARIOS:
        path = OUT/f'choices{s}.npz'
        assert c.digest(path)==records[str(s)]['sha256']
        with np.load(path) as f:
            methods = {k:f[k][None] for k in f.files}
        methods['f14'] = np.stack([np.load(F14/f'choices{s}_seed{sd}.npz')['primary'] for sd in SEEDS])
        with np.load(c.DEST/f'val_{s}.npz') as f:
            p,b = f['profiles'],f['blocks']
        for name,ids in methods.items():
            assert ids.shape[1:]==(len(p),5) and ids.min()>=0 and ids.max()<256
            assert (np.diff(np.sort(ids.astype(int),axis=2),axis=2)>0).all()
            gap = p.max(1)-p[np.arange(len(p))[None,:,None],ids].max(2)
            for scope,skip in [('all',0),('eligible',8)]:
                for block in np.unique(b):
                    m = (b==block)&(np.arange(len(p))%187>=skip)
                    a = gap[:,m]
                    rows.append(dict(scope=scope,s=s,block=block,method=name,n=m.sum(),apl=a.mean(dtype=float),
                        exact=100*(a==0).mean(),hit=100*(a<=3).mean(),severe=100*(a>10).mean()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'blocks.csv',index=False)
    for scope,part in df.groupby('scope'):
        stats,draws = [],[]
        keys = ['apl','exact','hit','severe']
        for s,g in part.groupby('s'):
            n = g.groupby('block').n.first().to_numpy()
            cube = np.stack([g.pivot(index='block',columns='method',values=k).to_numpy() for k in keys],2)
            names = sorted(g.method.unique())
            stats.append(pd.DataFrame(np.average(cube,axis=0,weights=n),index=names,columns=keys).assign(s=s))
            j = rng.integers(len(n),size=(4000,len(n)))
            draws.append((cube[j]*n[j,None,None]).sum(1)/n[j].sum(1)[:,None,None])
        result = pd.concat(stats).groupby(level=0)[keys].mean()
        sample = np.mean(draws,0)
        for i,k in enumerate(keys):
            diff = sample[:,:,i]-sample[:,[names.index('f14')],i]
            result[[k+'_lo',k+'_hi']] = np.percentile(diff,[2.5,97.5],axis=0).T
        if scope=='all':
            np.testing.assert_allclose(result.loc['f14',['apl','hit']],[1.95486125,90.502353],atol=1e-6)
        result.to_csv(OUT/f'{scope}.csv',index_label='method')
        print(scope,result.iloc[:,:6].round(4).to_string())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    frozen = {s:predict(s) for s in c.SCENARIOS}
    (OUT/'freeze.json').write_text(json.dumps(frozen,indent=2))
    score()
