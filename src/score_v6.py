"""Commit the cross-fitted training choice before development scoring."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src import score_v5 as old
from src.motion_v6 import CACHE,OUT,SC,SEEDS,v,verified,gps,motions,wrap,angle
from src.review_replay import deficit

MET=['hit','apl','severe','utility']


def verify():
    old.verify()
    for s in SC:
        assert verified(f'cv{s}')
        for seed in SEEDS:
            assert verified(f'long{s}_{seed}')
            name=f'predict{s}_{seed}'
            rec=json.loads((OUT/f'{name}.json').read_text())
            for path,key in [(CACHE/f'{name}.npz','lists'),(CACHE/f'{name}.joblib','weights'),
                             (Path(__file__).with_name('predict_v6.py'),'code')]:
                v.check(path,rec[key])


def policies(s):
    with np.load(v.CACHE/f'k64_s{s}.npz') as f:
        original,gps64=f['order'],f['gps']
    with np.load(CACHE/f'cv{s}.npz') as f:
        pool,cv=f['pool'],f['cv']
        for method in f.files:
            if method!='pool':
                yield method,0,f[method],gps64,pool if method in ('cv','raw_cv') else original
    for seed in SEEDS:
        with np.load(CACHE/f'long{s}_{seed}.npz') as f:
            yield 'long',seed,f['long'],cv,pool
        with np.load(v.CACHE/f'k64_s{s}_{seed}.npz') as f:
            start=f['full']
        with np.load(CACHE/f'predict{s}_{seed}.npz') as f:
            for key in f.files:
                yield key,seed,f[key],start if key.startswith(('gate','check')) else gps64,original


def rates(d):
    hit=100*(d<=3).mean()
    apl=d.mean(dtype=float)
    return dict(hit=hit,apl=apl,severe=100*(d>10).mean(),utility=hit-2*apl)


def records(split):
    rows,oracle=[],[]
    for s in SC:
        path=v.c.DEST/f'{split}_{s}.npz'
        v.check(path,path.with_suffix('.sha256').read_text().strip())
        with np.load(path) as f:
            ix=np.flatnonzero(np.arange(len(f['blocks']))%187>=27)
            p,b=f['profiles'][ix],f['blocks'][ix]
            previous=f['profiles'][ix-1]
        n=json.loads((v.OUT/f'k64_s{s}.json').read_text())['split']
        sl=slice(None,n) if split=='train' else slice(n,None)
        best=p.max(1)
        for k in [32,64,128,256,'cv']:
            path=CACHE/f'cv{s}.npz' if k=='cv' else v.CACHE/f'k{k}_s{s}.npz'
            with np.load(path) as f:
                order=f['pool' if k=='cv' else 'order'][sl]
            d=best-np.take_along_axis(p,order,1).max(1)
            if k==64:
                limits=d
            if k==256:
                assert (d==0).all()
            for block in np.unique(b):
                j=b==block
                oracle.append(dict(s=s,block=block,n=j.sum(),pool=k,**rates(d[j])))
        if split=='val':
            mechanism(s,p,b,previous,limits,sl)
        for key,seed,ids,base,order in policies(s):
            ids,base,order=ids[sl],base[sl],order[sl]
            d=deficit(p,ids)
            if key.startswith('inside'):
                assert (d>=limits).all()
            ref=deficit(p,base)
            ex=best-np.take_along_axis(p,order,1).max(1)>3
            for block in np.unique(b):
                j=b==block
                rows.append(dict(split=split,s=s,block=block,n=j.sum(),method=key,seed=seed,
                    **rates(d[j]),changed=100*(ids[j]!=base[j]).any(1).mean(),
                    excluded=int(ex[j].sum()),rescued=int((ex[j]&(d[j]<=3)).sum()),
                    damaged=int(((ref[j]<=3)&(d[j]>3)).sum())))
    baseline=pd.read_csv(v.OUT/f'{split}_blocks.csv')
    raw=pd.concat([baseline,pd.DataFrame(rows)],ignore_index=True)
    assert raw.method.nunique()==48 and not raw.duplicated(['method','s','block','seed']).any()
    assert (raw.groupby(['method','seed']).n.sum()==(46720 if split=='train' else 14240)).all()
    return raw,pd.DataFrame(oracle)


def mechanism(s,p,b,prev,lim,sl):
    rec=gps(s,'val')
    _,_,z,vel=motions(rec[2],rec[3])
    r=np.linalg.norm(z[:,-1,1],axis=1)
    speed=np.linalg.norm(vel[:,:,0],axis=2).mean(1)
    turn=np.abs(np.rad2deg(wrap(angle(vel[:,-1,0])-angle(vel[:,0,0]))))
    cross=(p.argmax(1)//64!=prev.argmax(1)//64)
    strata=dict(range_m=np.digitize(r,[20,50]),speed_mps=np.digitize(speed,[3,15]),
                heading_deg=np.digitize(turn,[5,20]),panel_change=cross.astype(int),
                excluded=(lim>3).astype(int),panel=p.argmax(1)//64)
    with np.load(v.CACHE/f'k64_s{s}.npz') as f:
        base=deficit(p,f['gps'][sl])
    rows=[]
    for seed in SEEDS:
        with np.load(v.CACHE/f'k64_s{s}_{seed}.npz') as f:
            d=deficit(p,f['full'][sl])
        for name,a in strata.items():
            for block in np.unique(b):
                for value in np.unique(a[b==block]):
                    j=(b==block)&(a==value)
                    rows.append(dict(s=s,block=block,seed=seed,variable=name,group=value,n=j.sum(),
                        gps_hits=(base[j]<=3).sum(),hits=(d[j]<=3).sum(),
                        gains=((base[j]>3)&(d[j]<=3)).sum(),damage=((base[j]<=3)&(d[j]>3)).sum(),
                        excluded=(lim[j]>3).sum(),recovered=((lim[j]>3)&(d[j]<=3)).sum(),
                        gps_loss=base[j].mean(dtype=float),loss=d[j].mean(dtype=float)))
    pd.DataFrame(rows).to_csv(OUT/f'strata{s}.csv',index=False)


def influence(raw):
    records=[]
    for s,g in raw.groupby('s'):
        for block in [None,*sorted(g.block.unique())]:
            keep=(raw.s!=s) if block is None else ~((raw.s==s)&(raw.block==block))
            x=raw[keep].groupby(['s','block','method','n'],as_index=False)[MET].mean()
            den=x.groupby(['s','method']).n.sum()
            y=x[MET].multiply(x.n,axis=0).groupby([x.s,x.method]).sum().div(den,axis=0)
            avg=y.groupby('method').mean()
            records.append(avg.assign(omit=s,block='all' if block is None else str(block)))
    return pd.concat(records)


def main():
    verify()
    for split in ['train','val']:
        raw,oracle=records(split)
        table,sc,draws=old.analysis(raw)
        for name,frame in [('blocks',raw),('oracle',oracle)]:
            frame.to_csv(OUT/f'{split}_{name}.csv',index=False)
        for name,frame in [('summary',table),('scenario',sc)]:
            frame.to_csv(OUT/f'{split}_{name}.csv',index_label='method')
        if split=='train':
            selected=old.choose(table)
            decision=dict(selected=selected,coverage=table.hit.idxmax(),loss=table.apl.idxmin(),
                          sha256=v.c.digest(OUT/'train_summary.csv'))
            path=OUT/'choice.json'
            if path.exists():
                assert json.loads(path.read_text())==decision
            path.write_text(json.dumps(decision,indent=2))
            print('training decision',decision,flush=True)
        else:
            influence(raw).to_csv(OUT/'influence.csv',index_label='method')
        old.intervals(table,draws,selected).to_csv(OUT/f'{split}_intervals.csv',index=False)
        print(split,table.sort_values('utility',ascending=False).iloc[:10,:4],flush=True)


if __name__=='__main__':
    main()
