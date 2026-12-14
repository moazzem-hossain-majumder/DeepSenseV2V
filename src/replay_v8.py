"""Five-probe feedback policies. No feedback from unprobed directions after initialization."""
from src.feedback_v8 import (np,pd,joblib,torch,OUT,CACHE,ROOT,v,SC,SEEDS,load,neural,
                             threadpool_limits,deficit,json,sys,Path)
from src import feedback_v8 as study


def local(w,k):
    left=np.clip(w%64-k//2,0,64-k)
    return 64*(w//64)[:,None]+left[:,None]+np.arange(k)


def merge(primary,secondary,k):
    a=np.column_stack([primary,secondary])
    first=~np.tril(a[:,:,None]==a[:,None,:],-1).any(2)
    use=first&(first.cumsum(1)<=k)
    assert (use.sum(1)==k).all()
    return a[use].reshape(len(a),k)


def track(d,lag,init,mode,k=5,guide=None):
    p=d['p']
    picks=np.tile(init[:k],(len(p),1))
    rng=np.random.default_rng(218)
    if mode=='particle':
        particles=np.empty((len(p),128),dtype=np.int16)
    for t in range(187):
        ids=d['starts'][d['lengths']>t]+t
        if t<lag:
            if mode=='warm':
                picks[ids]=np.argsort(-p[ids],axis=1,kind='stable')[:,:k]
            if mode=='particle':
                particles[ids]=rng.integers(0,256,(len(ids),128))
            continue
        last=ids-lag
        prev=picks[last]
        obs=np.take_along_axis(p[last],prev,axis=1)
        w=prev[np.arange(len(ids)),obs.argmax(1)]
        cand=local(w,k)
        if mode=='particle':
            a=particles[last]
            dist=np.abs(a[:,:,None].astype(int)-prev[:,None,:])
            dist=np.minimum(dist,256-dist)
            gain=np.exp((obs-obs.max(1,keepdims=True))/3)
            likelihood=.02+(np.exp(-dist**2/18)*gain[:,None,:]).sum(2)
            for i,row in enumerate(ids):
                pr=likelihood[i]/likelihood[i].sum()
                sample=rng.choice(a[i],128,p=pr)
                sample=(sample+np.rint(rng.normal(0,3,128)).astype(int))%256
                sample[:16]=rng.integers(0,256,16)
                particles[row]=sample
                cand[i]=np.argsort(-np.bincount(sample,minlength=256),kind='stable')[:k]
        if mode in ('hybrid','rf_exchange','fixed_mix') and t>=27:
            j=np.searchsorted(d['ix'],ids)
            assert (d['ix'][j]==ids).all()
            weak=(obs.max(1)-np.median(obs,axis=1))<1
            use=d['uncertain'][j]|weak
            mix3=merge(local(w,3),guide[j],5)
            mix1=merge(w[:,None],guide[j],5)
            cand=mix3 if mode=='fixed_mix' else np.where(use[:,None],mix3,mix1)
        picks[ids]=cand
    return picks[d['ix']]


def methods(d):
    s=d['s']
    receipt=json.loads((OUT/f'fold{s}.json').read_text())
    v.check(Path(study.__file__),receipt['code'])
    path=CACHE/f'fold{s}.joblib'
    v.check(path,receipt['digest'])
    default,tables,models=joblib.load(path)
    table={name:tables[k,d['bins'][:,k]] for k,name in enumerate(['instant','held','conditional'])}
    output={(name,0):a for name,a in table.items()}
    output['fixed',0]=np.tile(default,(len(d['ix']),1))
    prefix=f'k64_s{s}'
    assert v.exists(prefix)
    reg=joblib.load(v.CACHE/f'{prefix}.joblib')
    pools={}
    for key,dist in [('raw',d['dist']),('held',d['other'][:,0]),('conditional',d['other'][:,1])]:
        pools[key],base=v.start(reg,64,(d['x'],dist,d['m']))
        output['menu_'+key,0]=base
        output['nearest_'+key,0]=pools[key][:,:5]
    order=pools['raw']
    base=output['menu_raw',0]
    for seed,model in zip(SEEDS,models):
        key=f'{prefix}_{seed}'
        assert v.exists(key)
        blob=joblib.load(v.CACHE/f'{key}.joblib')
        comp=v.predict_parts(blob,v.features_b64(d['x'],order,base))
        ids=v.decode(comp,blob[0],order,base)
        output['exchange',seed]=ids
        output['joint',seed]=neural(model,d)
        output['rf_exchange',seed]=track(d,24,default,'rf_exchange',guide=ids)
    for lag in (1,5,24):
        for mode in ('cold','warm','particle','hybrid','fixed_mix'):
            output[f'{mode}{lag}',0]=track(d,lag,default,mode,guide=table['conditional'])
    return output,pools


def metrics(gap):
    hit=100*(gap<=3).mean()
    loss=gap.mean(dtype=float)
    return dict(hit=hit,loss=loss,severe=100*(gap>10).mean(),score=hit-2*loss)


def evaluate(d):
    out,pools=methods(d)
    p=d['power']
    ex={name:(p.max(1)-np.take_along_axis(p,a,1).max(1)>3) for name,a in pools.items()}
    rows=[]
    for (method,seed),ids in out.items():
        gap=deficit(p,ids)
        for group,j in [('all',np.ones(len(p),bool)),('slow',d['speed']<.5),
                       ('mid',(d['speed']>=.5)&(d['speed']<3)),('moving',d['speed']>=3),
                       ('crossing',d['change'])]:
            for block in np.unique(d['b'][j]):
                mask=j&(d['b']==block)
                rows.append(dict(s=d['s'],block=block,group=group,method=method,seed=seed,
                           n=mask.sum(),**metrics(gap[mask]),**{k:int(a[mask].sum()) for k,a in ex.items()}))
    return pd.DataFrame(rows),out


def eligible(name):
    return not name.startswith('warm') and (not name[-1].isdigit() or name.endswith('24'))


def summarize(raw):
    by=raw.groupby(['group','method','s','block','n'],as_index=False)[['hit','loss','severe','score']].mean()
    measures=['hit','loss','severe','score']
    sums=by[measures].mul(by.n,axis=0).groupby([by.group,by.method,by.s]).sum()
    sc=sums.div(by.groupby(['group','method','s']).n.sum(),axis=0)
    avg=sc.groupby(level=[0,1]).mean()
    avg['scenarios']=sc.groupby(level=[0,1]).size()
    return sc,avg


def main(split):
    if split=='test':
        lock=json.loads((OUT/'choice.json').read_text())
        for key,value in lock['code'].items():
            v.check(ROOT/key,value)
        v.check(OUT/'train_blocks.csv',lock['blocks'])
        assert not (OUT/'test_blocks.csv').exists()
    rows=[]
    for s in SC:
        print(split,s,flush=True)
        d=load(s,split)
        frame,out=evaluate(d)
        if split=='train':
            for seed in SEEDS:
                with np.load(v.CACHE/f'k64_s{s}_{seed}.npz') as f:
                    np.testing.assert_array_equal(out['exchange',seed],f['full'][:len(d['ix'])])
        rows.append(frame)
        np.savez(CACHE/f'{split}_{s}.npz',**{f'{key}_{seed}':ids for (key,seed),ids in out.items()})
        print('margin',d['margin'].min(),flush=True)
    raw=pd.concat(rows,ignore_index=True)
    sc,avg=summarize(raw)
    avg.to_csv(OUT/f'{split}_summary.csv')
    sc.to_csv(OUT/f'{split}_scenario.csv')
    raw.to_csv(OUT/f'{split}_blocks.csv',index=False)
    rank=avg.loc['all'].sort_values(['score','loss'],ascending=[False,True])
    print(rank.round(3),flush=True)
    if split=='train':
        selected=next(k for k in rank.index if eligible(k))
        keys=['src/feedback_v8.py','src/replay_v8.py','src/inference_v8.py','paper/FEEDBACK_V8.md']
        dec=dict(selected=selected,code={k:v.c.digest(ROOT/k) for k in keys},
                 blocks=v.c.digest(OUT/'train_blocks.csv'))
        (OUT/'choice.json').write_text(json.dumps(dec,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
