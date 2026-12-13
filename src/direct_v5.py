"""Generate full-codebook and postprocessing alternatives, with no outer scoring."""
import json
from pathlib import Path
import numpy as np
import torch
import joblib
from threadpoolctl import threadpool_limits
from src.selection_v5 import (CACHE, OUT, SEEDS, read, c, check, features, order_of,
                              StandardScaler, NearestNeighbors, ExtraTreesRegressor, exists)
from src.joint_risk_v4 import actions,menu,estimates,select
from src.posthoc_v3 import gpu_greedy


def library(train,offset):
    f,p=[],[]
    for data,profiles,*_ in train:
        x,d,_=data
        f.append(features(x,order_of(d,offset,64)))
        p.append(profiles)
    scale=StandardScaler().fit(np.concatenate(f))
    feats=scale.transform(np.concatenate(f))
    nn=NearestNeighbors(n_neighbors=128,algorithm='kd_tree').fit(feats)
    power=np.concatenate(p)
    return scale,nn,power.max(1,keepdims=True)-power,power


def fit_forest(feats,cost,seed):
    forest=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=64,max_features=.75,
                               random_state=seed,n_jobs=3).fit(feats,np.minimum(cost,15))
    forest.n_jobs=1
    # Fixed source representatives for a deterministic query independent of batch ordering.
    rng=np.random.default_rng(seed)
    lookup=[]
    for tree,ids in zip(forest.estimators_,forest.apply(feats).T):
        index=np.full((tree.tree_.node_count,2),-1,dtype=int)
        order=np.argsort(ids,kind='stable')
        labels,left,count=np.unique(ids[order],return_index=True,return_counts=True)
        index[labels]=order[left[:,None]+(rng.random((len(labels),2))*count[:,None]).astype(int)]
        assert (ids[index[labels]]==labels[:,None]).all()
        lookup.append(index)
    return forest,lookup


def retrieve(model,x):
    reg,lookup=model
    ids=np.column_stack([a[j] for a,j in zip(lookup,reg.apply(x).T)])
    assert ids.min()>=0 and ids.shape==(len(x),128)
    return ids


def permit(mat,base,proposal):
    def gaps(ids):
        return np.take_along_axis(mat,ids[:,None,:],2).min(2)
    a,b=gaps(base),gaps(proposal)
    ok=np.ones(len(a),bool)
    for i in (0,1):
        x,y=a[:,i::2],b[:,i::2]
        ok &= (x-y).mean(1,dtype=float)>=.5
        for t in (3,10):
            ok &= (y>t).sum(1)<=(x>t).sum(1)
    return ok


def refine(mat,base):
    ids=menu(mat,base)
    local=np.take_along_axis(mat,ids[:,None,:],2).transpose(0,2,1)
    act=torch.tensor(actions(),device='cuda')
    true,proxy=estimates(torch.as_tensor(local,device='cuda',dtype=torch.float64),act)
    answer={}
    for name,est,limit in [('single',true[:,:51],0),('joint',true,0),('approx',proxy,'max')]:
        cols=act[select(est,limit)].cpu().numpy()
        answer[name]=np.take_along_axis(ids,cols,1)
    proposal=answer['joint']
    ok=permit(mat,base,proposal)
    answer['selective']=np.where(ok[:,None],proposal,base)
    return answer


def direct(power,nbr):
    votes=np.zeros((len(nbr),256),int)
    np.add.at(votes,(np.arange(len(nbr))[:,None],power.argmax(1)[nbr]),1)
    linear=10**(power.astype(float)/10)
    avg=np.concatenate([linear[j].mean(1) for j in np.array_split(nbr,1+len(nbr)//100)])
    return dict(winner=np.argsort(-votes,kind='stable')[:,:5],
                mean=np.argsort(-avg,kind='stable')[:,:5])


def main():
    train={s:read(s,'train') for s in c.SCENARIOS}
    for s in c.SCENARIOS:
        prefix=f'k64_s{s}'
        assert exists(prefix)
        x,d,_=[np.concatenate((a,b)) for a,b in zip(train[s][0],read(s,'val')[0])]
        reg=joblib.load(CACHE/f'{prefix}.joblib')
        scale,nn,cost,p=library([train[i] for i in c.SCENARIOS if i!=s],reg[0])
        q=scale.transform(features(x,order_of(d,reg[0],64)))
        nbr=nn.kneighbors(q,return_distance=False)
        for seed in SEEDS:
            assert exists(f'{prefix}_{seed}')
            name=f'direct{s}_{seed}'
            rec=OUT/f'{name}.json'
            path=CACHE/f'{name}.npz'
            weights=CACHE/f'{name}.joblib'
            if rec.exists():
                meta=json.loads(rec.read_text())
                for f,k in [(path,'sha256'),(weights,'weights'),(Path(__file__),'source')]:
                    check(f,meta[k])
                continue
            print('direct',s,seed,flush=True)
            result=direct(p,nbr) if seed==218 else {}
            model=fit_forest(nn._fit_X,cost,seed)
            joblib.dump(model,weights)
            index=retrieve(model,q)
            base=np.load(CACHE/f'{prefix}_{seed}.npz')['full']
            parts=[]
            for j in np.array_split(np.arange(len(q)),1+len(q)//96):
                out=refine(cost[nbr[j]],base[j])
                for k,w in [('hit',0.),('mix',.5),('power',1.)]:
                    out['forest_'+k]=gpu_greedy(cost[index[j]],w)
                parts.append(out)
            result.update({k:np.concatenate([v[k] for v in parts]) for k in parts[0]})
            np.savez(path,**result)
            rec.write_text(json.dumps(dict(s=s,seed=seed,source=c.digest(Path(__file__)),
                           sha256=c.digest(path),weights=c.digest(weights),
                           gpu=torch.cuda.get_device_name()),indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
