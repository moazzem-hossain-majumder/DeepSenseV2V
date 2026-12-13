"""Single-query CPU/CUDA deployment-cost benchmark with private fold artifacts."""
import json
import time
import os
import joblib
import numpy as np
import pandas as pd
import torch
import psutil
from threadpoolctl import threadpool_limits
from src.compiled_review import pack,evaluate
from src.selection_v5 import CACHE,OUT,read,tr,c,features_b64,order_of,features,decode,exists,check
from src.joint_risk_v4 import geometry,actions,menu,estimates,select
from src.direct_v5 import library,retrieve,permit,gpu_greedy

EXTRA=('single','joint','approx','selective')


def components(blob, simple):
    anchors,parts=blob
    models=[]
    for boost,tree in parts:
        models.extend(boost)
        if not simple:
            models.extend(tree)
    return anchors,pack(models)


def split(raw,simple):
    size=50 if simple else 101
    out=[]
    for a in (raw[:size],raw[size:]):
        v=a[None].astype('f')
        item=dict(hl=v[:,:5],hr=v[:,5:50])
        if not simple:
            item.update(el=v[:,50:55],er=v[:,55:100],ex=v[:,100:].ravel())
        out.append(item)
    return out


class Policy:
    """Input shape (9,6) in CSV GPS column order, plus nine logged times in seconds."""
    def __init__(self,s,k,seed=218):
        self.s,self.k=s,k
        prefix=f'k{k}_s{s}'
        assert exists(prefix)
        self.off,self.ranks,reg=joblib.load(CACHE/f'{prefix}.joblib')
        self.gps=pack([reg])
        if k!=256:
            name=f'{prefix}_{seed}'
            assert exists(name)
            blob=joblib.load(CACHE/f'{name}.joblib')
            self.trees={v:components(blob,v) for v in [False,True]}
        if k==64:
            data=[read(i,'train') for i in c.SCENARIOS if i!=s]
            self.scale,self.nn,self.cost,p=library(data,self.off)
            self.votes=p.argmax(1)
            self.linear=10**(p.astype(float)/10)
            model=CACHE/f'direct{s}_{seed}.joblib'
            check(model,json.loads((OUT/f'direct{s}_{seed}.json').read_text())['weights'])
            self.forest=joblib.load(model)
            self.act=torch.tensor(actions(),device='cuda')

    def predict(self,g,t,name):
        assert g.shape==(9,6) and t.shape==(9,) and np.isfinite(g).all() and (np.diff(t)>0).all()
        z,d=geometry(g[None,-5:],t[None,-5:])
        v,m=tr.trajectory(g[None],t[None])
        x=np.column_stack((np.delete(z,[0,2],axis=1),v)).astype('f')
        order=order_of(d,self.off,self.k)
        if name in ('winner','mean') or name.startswith('forest_') or name in EXTRA:
            assert self.k==64
            q=self.scale.transform(features(x,order))
            if name.startswith('forest_'):
                j=retrieve(self.forest,q)
                return gpu_greedy(self.cost[j],dict(forest_hit=0.,forest_mix=.5,forest_power=1.)[name])[0]
            j=self.nn.kneighbors(q,return_distance=False)
            if name=='winner':
                return np.argsort(-np.bincount(self.votes[j[0]],minlength=256),kind='stable')[:5]
            if name=='mean':
                return np.argsort(-self.linear[j[0]].mean(0),kind='stable')[:5]
        base=tr.menu(order,self.ranks,m)[0,c.choose(evaluate(x[0],*self.gps)[None],0.)]
        if name==f'gps{self.k}':
            return base[0]
        simple=name==f'simple{self.k}'
        assert self.k!=256 and (simple or name==f'full{self.k}' or name in EXTRA)
        anchors,packed=self.trees[simple]
        order=order.astype('uint8')
        raw=evaluate(features_b64(x,order,base)[0],*packed)
        first=decode(split(raw,simple),anchors,order,base,simple)
        if name not in EXTRA:
            return first[0]
        mat=self.cost[j]
        ids=menu(mat,first)
        local=np.take_along_axis(mat,ids[:,None,:],axis=2).transpose(0,2,1)
        act=self.act[:51] if name=='single' else self.act
        exact,proxy=estimates(torch.as_tensor(local,device='cuda',dtype=torch.float64),act)
        index=select(proxy,'max') if name=='approx' else select(exact,0)
        proposal=np.take_along_axis(ids,act[index].cpu().numpy(),axis=1)
        if name=='selective' and not permit(mat,first,proposal)[0]:
            return first[0]
        return proposal[0]


def benchmark(s,k):
    model=Policy(s,k)
    with np.load(c.DEST/f'val_{s}.npz') as f:
        ix,g,t=tr.histories(f['gps'],f['times'],f['rows'],9)
    ix=ix%187>=27
    g,t=g[np.flatnonzero(ix)-19],t[np.flatnonzero(ix)-19]
    prefix=f'k{k}_s{s}'
    n=len(g)
    reference={f'gps{k}':np.load(CACHE/f'{prefix}.npz')['gps'][-n:]}
    if k!=256:
        with np.load(CACHE/f'{prefix}_218.npz') as f:
            reference.update({key+str(k):f[key][-n:] for key in f.files})
    if k==64:
        with np.load(CACHE/f'direct{s}_218.npz') as f:
            reference.update({key:f[key][-n:] for key in f.files})
    times={name:[] for name in reference}
    names=list(reference)
    for i,j in enumerate(np.linspace(0,n-1,55,dtype=int)):
        for name in names:
            gpu=name in EXTRA or name.startswith('forest')
            if gpu:
                torch.cuda.synchronize()
            stamp=time.perf_counter_ns()
            pred=model.predict(g[j],t[j],name)
            if gpu:
                torch.cuda.synchronize()
            elapsed=(time.perf_counter_ns()-stamp)/1e6
            np.testing.assert_array_equal(pred,reference[name][j])
            if i>=5:
                times[name].append(elapsed)
        names=names[1:]+names[:1]
    for name,a in times.items():
        yield dict(s=s,k=k,method=name,seed=218,n=len(a),median_ms=np.median(a),
                   p95_ms=np.percentile(a,95),process_mib=psutil.Process(os.getpid()).memory_info().rss/2**20)


if __name__=='__main__':
    records=[]
    with threadpool_limits(limits=1):
        for s in c.SCENARIOS:
            for k in (64,32,128,256):
                records.extend(benchmark(s,k))
                print(s,k,len(records),flush=True)
    pd.DataFrame(records).to_csv(OUT/'latency.csv',index=False)
