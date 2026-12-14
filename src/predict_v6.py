"""Full-feature direct selectors and split-neighborhood refinements."""
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from src.motion_v6 import CACHE,OUT,SC,SEEDS,v,cross,join
from src import direct_v5 as direct
from src.joint_risk_v4 import actions,menu,estimates,select


def restricted(cost,order,weight):
    x=torch.as_tensor(cost,device='cuda',dtype=torch.float64)
    u=(1-weight)*15*(x<=3).double()+weight*(15-x).clamp_min(0)
    allowed=torch.zeros_like(x[:,0],dtype=torch.bool)
    allowed.scatter_(1,torch.as_tensor(order.astype('int64'),device='cuda'),True)
    top=torch.zeros_like(x[:,:,:1])
    out=[]
    for _ in range(5):
        j=torch.maximum(top,u).sum(1).masked_fill(~allowed,-torch.inf).argmax(1,keepdim=True)
        allowed.scatter_(1,j,False)
        top=torch.maximum(top,u.gather(2,j[:,None].expand(-1,x.shape[1],-1)))
        out.append(j)
    return torch.cat(out,1).cpu().numpy()


def net(x,cost,q,seed,order):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(26,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                        nn.Linear(256,512)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    a=torch.as_tensor(x,dtype=torch.float32,device='cuda')
    y=torch.as_tensor(cost,dtype=torch.float32,device='cuda')
    target=torch.cat(((y<=3).float(),(1-y/15).clamp_min(0)),1)
    for epoch in range(24):
        for j in torch.randperm(len(a),device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(a[j]),target[j])
            loss.backward()
            opt.step()
    with torch.no_grad():
        hit,power=model(torch.as_tensor(q,dtype=torch.float32,device='cuda')).sigmoid().chunk(2,1)
        out={}
        for key,score in [('hit',hit),('power',power),('mix',hit+power)]:
            rank=np.argsort(-score.cpu().numpy(),axis=1,kind='stable')
            out['net_'+key]=rank[:,:5]
            mask=np.zeros_like(rank,dtype=bool)
            np.put_along_axis(mask,order,True,axis=1)
            out['inside_net_'+key]=rank[np.take_along_axis(mask,rank,1)].reshape(len(q),64)[:,:5]
    return out,model.cpu().state_dict()


def gaps(mat,ids):
    return np.take_along_axis(mat,ids[:,None,:],axis=2).min(2).astype(float)


def gate(mat,base,proposal):
    a,b=gaps(mat,base),gaps(mat,proposal)
    ok=np.ones(len(a),bool)
    gain=[]
    for i in (0,1):
        x,y=a[:,i::2],b[:,i::2]
        gain.append((x-y).mean(1))
        for t in (3,10):
            ok &= (y>t).sum(1)<=(x>t).sum(1)
    return {f'gate{int(t*100)}':np.where((ok&(np.minimum(*gain)>=t))[:,None],proposal,base)
            for t in (0,.25,.5,.75,1)}


def holdout(mat,base):
    ids=menu(mat[:,:64],base)
    local=np.take_along_axis(mat[:,:64],ids[:,None,:],2).transpose(0,2,1)
    act=torch.tensor(actions(),device='cuda')
    exact,_=estimates(torch.as_tensor(local,device='cuda',dtype=torch.float64),act)
    candidate=np.take_along_axis(ids,act[select(exact,0)].cpu().numpy(),1)
    x,y=gaps(mat[:,64:],base),gaps(mat[:,64:],candidate)
    delta=100*((y<=3).astype(float)-(x<=3))+2*(x-y)
    safe=(y>10).sum(1)<=(x>10).sum(1)
    return {f'check{i}':np.where((safe&(delta.mean(1)>i*delta.std(1,ddof=1)/8))[:,None],
                                 candidate,base) for i in (0,1)}


def main():
    assert torch.cuda.is_available()
    train={s:v.read(s,'train') for s in SC}
    for s in SC:
        print('preparing',s,flush=True)
        prefix=f'k64_s{s}'
        assert v.exists(prefix)
        query=join(train[s][0],v.read(s,'val')[0])
        with np.load(v.CACHE/f'{prefix}.npz') as f:
            order,base=f['order'],f['gps']
        x,o,b,p,_=cross(train,s)
        scale=v.StandardScaler().fit(v.features_b64(x,o,b))
        fit=scale.transform(v.features_b64(x,o,b))
        q=scale.transform(v.features_b64(query[0],order,base))
        offset=joblib.load(v.CACHE/f'{prefix}.joblib')[0]
        norm,nn128,cost,power=direct.library([train[i] for i in SC if i!=s],offset)
        np.testing.assert_array_equal(p,power)
        near=nn128.kneighbors(norm.transform(v.features(query[0],order)),return_distance=False)
        for seed in SEEDS:
            name=f'predict{s}_{seed}'
            rec=OUT/f'{name}.json'
            pred=CACHE/f'{name}.npz'
            weights=CACHE/f'{name}.joblib'
            if rec.exists():
                data=json.loads(rec.read_text())
                for file,key in [(Path(__file__),'code'),(pred,'lists'),(weights,'weights')]:
                    v.check(file,data[key])
                continue
            print('learning',s,seed,flush=True)
            result,state=net(fit,cost,q,seed,order)
            forest=direct.fit_forest(fit,cost,seed)
            sampled=direct.retrieve(forest,q)
            joblib.dump((scale,state,forest),weights)
            assert v.exists(f'{prefix}_{seed}')
            with np.load(v.CACHE/f'{prefix}_{seed}.npz') as f:
                initial=f['full']
            with np.load(v.CACHE/f'direct{s}_{seed}.npz') as f:
                joint,prior=f['joint'],f['selective']
            batches=[]
            for j in np.array_split(np.arange(len(q)),1+len(q)//96):
                mat=cost[near[j]]
                row=gate(mat,initial[j],joint[j])
                np.testing.assert_array_equal(row.pop('gate50'),prior[j])
                row.update(holdout(mat,initial[j]))
                leaf=cost[sampled[j]]
                for key,w in [('hit',0.),('mix',.5),('power',1.)]:
                    row['wide_'+key]=direct.gpu_greedy(leaf,w)
                    row['inside_'+key]=restricted(leaf,order[j],w)
                batches.append(row)
            result.update({k:np.concatenate([a[k] for a in batches]) for k in batches[0]})
            assert len(result)==18
            for key,ids in result.items():
                assert ids.shape==(len(q),5) and (np.diff(np.sort(ids.astype(int)))>0).all()
                if key.startswith('inside'):
                    assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            np.savez(pred,**result)
            rec.write_text(json.dumps(dict(s=s,seed=seed,code=v.c.digest(Path(__file__)),
                lists=v.c.digest(pred),weights=v.c.digest(weights),gpu=torch.cuda.get_device_name()),indent=2))
            print('saved',name,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
