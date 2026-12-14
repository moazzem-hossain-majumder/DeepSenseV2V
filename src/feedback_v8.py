"""Frozen delayed replay. Fit and evaluate in separate processes."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import joblib
from threadpoolctl import threadpool_limits
from src import selection_v5 as v
from src.joint_risk_v4 import geometry
from src.review_replay import deficit
from src.heading_audit_v7 import held

ROOT=v.ROOT
OUT=ROOT/'results/feedback_v8'
CACHE=ROOT/'data/processed/feedback_v8'
SC=(36,37,38,39)
SEEDS=(218,42,7)


def load(s,split):
    assert split in ('train','test')
    path=(v.c.DEST if split=='train' else ROOT/'data/processed/locked_eval_v1')/f'{split}_{s}.npz'
    v.check(path,path.with_suffix('.sha256').read_text().strip())
    with np.load(path) as f:
        b,rows,y,p,t,g=[f[k] for k in ('blocks','rows','targets','profiles','times','gps')]
    seq=np.cumsum(np.r_[True,np.diff(y)!=1])-1
    starts=np.flatnonzero(np.r_[True,np.diff(seq)!=0])
    lengths=np.diff(np.r_[starts,len(y)])
    assert set(lengths)<={186,187}
    pos=np.arange(len(y))-starts[seq]
    ix=np.flatnonzero(pos>=27)
    j=ix-19
    assert (y[ix]-rows[j,-1]==24).all()
    prev=j[:,None]-np.arange(8,0,-2)
    G=np.concatenate([g[prev,0],g[j]],axis=1)
    T=np.column_stack([t[prev,0],t[j]])
    assert (np.diff(T,axis=1)>0).all()
    df=pd.read_csv(ROOT/f'data/raw/scenario{s}/scenario{s}.csv',
                   usecols=['abs_index','unit1_gps1_lat','unit1_gps1_lon','unit1_gps1','unit2_gps1','timestamp','unit1_pwr1'])
    idx=pd.Index(df.abs_index)
    xy=df[['unit1_gps1_lat','unit1_gps1_lon']].to_numpy()
    loc=idx.get_indexer(rows[j,-1])
    assert loc.min()>=0
    from src.gps_provenance import seconds
    stamp=np.maximum(seconds(df.unit1_gps1),seconds(df.unit2_gps1))
    ids=idx.get_indexer((rows[j,-1,None]-np.arange(16,-1,-2)).ravel()).reshape(-1,9)
    target=idx.get_indexer(y[ix])
    assert ids.min()>=0 and target.min()>=0
    end=np.minimum(seconds(df.timestamp),seconds(df.unit1_pwr1))
    margin=end[target]-stamp[ids].max(1)-.5
    assert margin.min()>=1
    d=G[:,-1,:2]-G[:,-2,:2]
    a=np.arctan2(d[:,0],d[:,1])
    h=a.copy()
    for block in np.unique(b):
        ii=np.flatnonzero(b[ix]==block)
        first=idx.get_loc(rows[b==block][0,0])
        h[ii]=held(xy,first,loc[ii],a[ii])
    z=np.deg2rad(G[:,:,[0,1,3,4]].reshape(len(ix),9,2,2)-G[:,-1:,None,:2])*6371000
    z[:,:,:,1]*=np.cos(np.deg2rad(G[:,-1,0]))[:,None,None]
    vel=np.diff(z,axis=1)/np.diff(T,axis=1)[:,:,None,None]
    speed=np.linalg.norm(vel[:,:,0],axis=2)
    mean=speed.mean(1)
    change=(speed.min(1)<3)&(speed.max(1)>=3)
    switch=np.where(mean<3,h,a)
    r=G[:,-1,:2]-G[:,-1,3:5]+2.5*(d-G[:,-1,3:5]+G[:,-2,3:5])
    bearing=np.arctan2(r[:,0],r[:,1])
    theta=np.stack([a,h,switch],1)-bearing[:,None]+np.pi/4
    cur=G[:,-1,:2]-G[:,-1,3:5]
    rel=np.stack([a,h,switch],1)-np.arctan2(cur[:,0],cur[:,1])[:,None]
    distance=np.linalg.norm(z[:,-1,1],axis=1)
    bins=(np.floor((rel+np.pi)*72/(2*np.pi)).astype(int)%72)*2+(distance[:,None]<20)
    context,dist=geometry(G[:,-5:],T[:,-5:])
    extra,m=v.tr.trajectory(G,T)
    x=np.column_stack([np.delete(context,[0,2],axis=1),extra]).astype('f')
    features=np.column_stack((x,np.sin(rel),np.cos(rel),mean,speed.std(1),
                               np.cos(a-h),np.sin(a-h))).astype('f')
    raw=np.abs((theta[:,1:,None].astype('f')-np.linspace(-np.pi,np.pi,256)+np.pi)%(2*np.pi)-np.pi).astype('f')
    return dict(s=s,b=b[ix],ix=ix,pos=pos,seq=seq,starts=starts,lengths=lengths,p=p,
                power=p[ix],x=x,dist=dist,other=raw,m=m,feat=features,bins=bins,speed=mean,
                change=change,margin=margin,uncertain=(mean<3)|(np.cos(a-h)<.866))


def greedy(p,k):
    cost=p.max(1,keepdims=True)-p
    good=cost<=3
    bonus=-1e-6*np.minimum(cost,15).mean(0)
    order=[]
    for _ in range(k):
        score=good.sum(0)+bonus
        score[order]=-np.inf
        pick=score.argmax()
        order.append(pick)
        good[good[:,pick]]=False
    return np.array(order)


def fit_lookup(data):
    p=np.concatenate([d['power'] for d in data])
    bins=np.concatenate([d['bins'] for d in data])
    default=greedy(p,5)
    tables=np.empty((3,144,5),int)
    for k in range(3):
        for i in range(144):
            idx=bins[:,k]==i
            tables[k,i]=greedy(p[idx],5) if idx.sum()>=40 else default
    return default,tables


def network(width):
    return nn.Sequential(nn.Linear(width,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,1280))


def expected(prob,u):
    # Five independent draws. Integrate the survival function of their maximum.
    val,order=u.sort(dim=1)
    cdf=prob.gather(2,order[:,None,:].expand(-1,5,-1)).cumsum(2).prod(1)
    return val[:,-1]-(cdf[:,:-1]*val.diff(dim=1)).sum(1)


def top(prob):
    # Greedy decoding in slot order without duplicates.
    out=[]
    for i in range(5):
        a=prob[:,i].clone()
        if out:
            a.scatter_(1,torch.stack(out,1),-1.)
        out.append(a.argmax(1))
    return torch.stack(out,1).cpu().numpy()


def learn(data,w,seed):
    torch.manual_seed(seed)
    f=np.concatenate([d['feat'] for d in data])
    p=np.concatenate([d['power'] for d in data])
    scale=v.StandardScaler().fit(f)
    x=torch.tensor(scale.transform(f),device='cuda')
    gap=torch.tensor(p.max(1,keepdims=True)-p,device='cuda',dtype=torch.float)
    util=(1-w)*(gap<=3).float()+w*(1-gap/15).clamp_min(0)
    model=network(x.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(20):
        for j in torch.randperm(len(x),device='cuda').split(512):
            logits=model(x[j]).reshape(-1,5,256)
            loss=-expected(logits.softmax(2),util[j]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return scale,model.cpu().state_dict()


def neural(bundle,d):
    scale,state=bundle
    x=torch.tensor(scale.transform(d['feat']),device='cuda')
    model=network(x.shape[1])
    model.load_state_dict(state)
    with torch.no_grad():
        return top(model.cuda()(x).reshape(-1,5,256).softmax(2))


def score(p,ids):
    gap=deficit(p,ids)
    return (gap<=3).mean()*100-2*gap.mean(dtype=float)


def fit(data,s):
    src=[data[k] for k in SC if k!=s]
    default,tables=fit_lookup(src)
    grid={}
    for w in (.25,.75):
        scores=[]
        for i in range(3):
            model=learn([x for j,x in enumerate(src) if j!=i],w,218)
            scores.append(score(src[i]['power'],neural(model,src[i])))
        grid[w]=scores
        print(s,w,scores,flush=True)
    best=max(grid,key=lambda k:np.mean(grid[k]))
    models=[learn(src,best,seed) for seed in SEEDS]
    dest=CACHE/f'fold{s}.joblib'
    joblib.dump((default,tables,models),dest)
    (OUT/f'fold{s}.json').write_text(json.dumps(dict(s=s,grid=grid,weight=best,
        gpu=torch.cuda.get_device_name(),digest=v.c.digest(dest),code=v.c.digest(Path(__file__))),indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        OUT.mkdir(exist_ok=True)
        CACHE.mkdir(exist_ok=True)
        train={s:load(s,'train') for s in SC}
        for s in SC:
            if not (OUT/f'fold{s}.json').exists():
                fit(train,s)
