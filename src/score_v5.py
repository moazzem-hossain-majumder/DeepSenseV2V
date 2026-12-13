"""Freeze the training selection before reading development profiles."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.selection_v5 import SEEDS,OUT,CACHE,WIDTHS,c,exists,check
from src.review_replay import deficit

KEYS=['hit','apl','severe','utility','changed','excluded','rescued','damaged']


def verify():
    for s in c.SCENARIOS:
        for k in WIDTHS:
            prefix=f'k{k}_s{s}'
            assert exists(prefix)
            if k!=256:
                for seed in SEEDS:
                    assert exists(f'{prefix}_{seed}')
        for seed in SEEDS:
            name=f'direct{s}_{seed}'
            rec=json.loads((OUT/f'{name}.json').read_text())
            for path,key in [(CACHE/f'{name}.npz','sha256'),(CACHE/f'{name}.joblib','weights'),
                             (Path(__file__).with_name('direct_v5.py'),'source')]:
                check(path,rec[key])


def lists(s):
    for k in WIDTHS:
        prefix=f'k{k}_s{s}'
        with np.load(CACHE/f'{prefix}.npz') as f:
            base,order=f['gps'],f['order']
        assert order.shape[1]==k and (base[:,:,None]==order[:,None,:]).any(2).all()
        yield f'gps{k}',0,base,base,order
        if k==256:
            continue
        for seed in SEEDS:
            with np.load(CACHE/f'{prefix}_{seed}.npz') as f:
                for family in ('full','simple'):
                    yield f'{family}{k}',seed,f[family],base,order
                prior=f['full']
            if k==64:
                with np.load(CACHE/f'direct{s}_{seed}.npz') as f:
                    for name in f.files:
                        direct=name in ('winner','mean') or name.startswith('forest')
                        yield name,0 if name in ('winner','mean') else seed,f[name],base if direct else prior,order


def blocks(split):
    records=[]
    for s in c.SCENARIOS:
        path=c.DEST/f'{split}_{s}.npz'
        check(path,path.with_suffix('.sha256').read_text().strip())
        with np.load(path) as f:
            ix=np.flatnonzero(np.arange(len(f['blocks']))%187>=27)
            power,b=f['profiles'][ix],f['blocks'][ix]
        receipt=json.loads((OUT/f'k64_s{s}.json').read_text())
        sl=slice(None,receipt['split']) if split=='train' else slice(receipt['split'],None)
        for method,seed,ids,base,order in lists(s):
            ids,base,order=ids[sl],base[sl],order[sl]
            gap=deficit(power,ids)
            old=deficit(power,base)
            excluded=power.max(1)-np.take_along_axis(power,order,1).max(1)>3
            mask=(ids!=base).any(1)
            for block in np.unique(b):
                j=b==block
                a=gap[j]
                hit=100*(a<=3).mean()
                loss=a.mean(dtype=float)
                records.append(dict(split=split,s=s,block=block,n=len(a),method=method,seed=seed,
                    hit=hit,apl=loss,severe=100*(a>10).mean(),utility=hit-2*loss,
                    changed=100*mask[j].mean(),excluded=int(excluded[j].sum()),
                    rescued=int((excluded[j]&(a<=3)).sum()),damaged=int(((old[j]<=3)&(a>3)).sum())))
    raw=pd.DataFrame(records)
    assert raw.method.nunique()==19 and not raw.duplicated(['method','s','block','seed']).any()
    assert (raw.groupby(['method','seed']).n.sum()==(46720 if split=='train' else 14240)).all()
    return raw


def analysis(raw):
    seeds=raw.groupby(['method','s','block','n'],as_index=False)[KEYS].mean()
    rates,draws,scenarios=[],[],[]
    rng=np.random.default_rng(218)
    names=sorted(raw.method.unique())
    for s,g in seeds.groupby('s'):
        n=g.groupby('block').n.first().to_numpy()
        x=np.stack([g.pivot(index='block',columns='method',values=k)[names].to_numpy() for k in KEYS[:5]],2)
        assert np.isfinite(x).all()
        mean=np.average(x,axis=0,weights=n)
        rates.append(mean)
        scenarios.append(pd.DataFrame(mean,index=names,columns=KEYS[:5]).assign(s=s))
        j=rng.integers(len(n),size=(4000,len(n)))
        draws.append(np.einsum('ij,ijkl->ikl',n[j],x[j])/n[j].sum(1)[:,None,None])
    table=pd.DataFrame(np.mean(rates,0),index=names,columns=KEYS[:5])
    table['utility_without36']=np.mean(rates[1:],0)[:,3]
    for key in KEYS[5:]:
        table[key]=seeds.groupby('method')[key].sum()
    return table,pd.concat(scenarios),np.mean(draws,0)


def choose(table):
    return table.sort_index().sort_values(['utility','apl'],ascending=[False,True],kind='stable').index[0]


def intervals(table,sample,selected):
    result=[]
    names=table.index.tolist()
    for key in ['hit','apl','utility','severe']:
        x=sample[:,:,KEYS.index(key)]
        delta=np.stack([x-x[:,[names.index(ref)]] for ref in ('gps64','full64')],1)
        point=table[key].to_numpy()
        mid=np.stack([point-table.loc[ref,key] for ref in ('gps64','full64')])
        radius=np.quantile(np.abs(delta-mid).max((1,2)),.95)
        for i,ref in enumerate(('gps64','full64',selected)):
            values=x-x[:,[names.index(ref)]]
            low,high=np.percentile(values,[2.5,97.5],axis=0)
            for j,name in enumerate(names):
                diff=point[j]-table.loc[ref,key]
                result.append(dict(metric=key,ref=ref,method=name,delta=diff,low=low[j],high=high[j],
                        simultaneous_low=diff-radius if i<2 else np.nan,
                        simultaneous_high=diff+radius if i<2 else np.nan))
    return pd.DataFrame(result).drop_duplicates(['metric','ref','method'])


def main():
    verify()
    for split in ['train','val']:
        raw=blocks(split)
        table,scenario,draws=analysis(raw)
        for key,value in [('summary',table),('scenario',scenario)]:
            value.to_csv(OUT/f'{split}_{key}.csv',index_label='method')
        raw.to_csv(OUT/f'{split}_blocks.csv',index=False)
        if split=='train':
            selected=choose(table)
            decision=dict(selected=selected,coverage=table.hit.idxmax(),loss=table.apl.idxmin(),
                          criterion='hit_pct - 2 * apl_db',sha256=c.digest(OUT/'train_summary.csv'))
            dest=OUT/'choice.json'
            if dest.exists():
                assert json.loads(dest.read_text())==decision
            dest.write_text(json.dumps(decision,indent=2))
            print('selected',decision,flush=True)
        intervals(table,draws,selected).to_csv(OUT/f'{split}_intervals.csv',index=False)
        print(split,table.sort_values('utility',ascending=False).round(4).to_string(),flush=True)


if __name__=='__main__':
    main()
