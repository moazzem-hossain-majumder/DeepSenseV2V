"""Post-review diagnostics. No refitting. Run from repository root."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/heading_audit_v7'


def track(power,lag,warm):
    sets=np.empty(power.shape[:2]+(5,),int)
    sets[:,:lag]=np.argsort(-power[:,:lag],axis=2)[:,:,:5] if warm else np.arange(30,35)
    for t in range(lag,power.shape[1]):
        prev=sets[:,t-lag]
        measured=np.take_along_axis(power[:,t-lag],prev,1)
        w=prev[np.arange(len(power)),measured.argmax(1)]
        sets[:,t]=(64*(w//64)+np.clip(w%64-2,0,59))[:,None]+np.arange(5)
    return sets


def held(xy,first,queries,default):
    anchor=first
    out=default.copy()
    last=None
    ptr=0
    for k in range(first,queries[-1]+1):
        d=xy[k]-xy[anchor]
        if np.linalg.norm(np.deg2rad(d)*[6371000,6371000*np.cos(np.deg2rad(xy[k,0]))])>=3:
            last=np.arctan2(*d)
            anchor=k
        if queries[ptr]==k:
            if last is not None:
                out[ptr]=last
            ptr+=1
    assert ptr==len(queries)
    return out


def audit(s,offset):
    df=pd.read_csv(ROOT/f'data/raw/scenario{s}/scenario{s}.csv',
                   usecols=['abs_index','unit1_gps1_lat','unit1_gps1_lon'])
    idx=pd.Index(df.abs_index)
    xy=df[['unit1_gps1_lat','unit1_gps1_lon']].to_numpy()
    with np.load(ROOT/f'data/processed/isolated_v1/val_{s}.npz') as f:
        blocks,rows,profiles,times,gps=[f[k] for k in ('blocks','rows','profiles','times','gps')]
        ix=np.flatnonzero(np.arange(len(blocks))%187>=27)
        j=ix-19
        assert (f['targets'][ix]-rows[j,-1]==24).all()
    q=idx.get_indexer(rows[j,-1])
    assert q.min()>=0
    p=profiles[ix]
    g=np.concatenate([gps[j[:,None]-np.arange(8,0,-2),0],gps[j]],axis=1)
    t=np.column_stack([times[j[:,None]-np.arange(8,0,-2),0],times[j]])
    z=np.deg2rad(g[:,:,:2]-g[:,-1:,:2])*6371000
    z[:,:,1]*=np.cos(np.deg2rad(g[:,-1,0]))[:,None]
    speed=(np.linalg.norm(np.diff(z,axis=1),axis=2)/np.diff(t,axis=1)).mean(1)
    step=g[:,-1,:2]-g[:,-2,:2]
    r=g[:,-1,:2]-g[:,-1,3:5]+2.5*(step-g[:,-1,3:5]+g[:,-2,3:5])
    head=np.arctan2(step[:,0],step[:,1])
    corrected=head.copy()
    for block in np.unique(blocks):
        ids=np.flatnonzero(blocks[ix]==block)
        first=idx.get_loc(rows[blocks==block][0,0])
        corrected[ids]=held(xy,first,q[ids],head[ids])
    def pool(h):
        theta=((h-np.arctan2(r[:,0],r[:,1])+np.pi/4+np.pi)%(2*np.pi)-np.pi).astype('f')
        d=abs((theta[:,None]-np.linspace(-np.pi,np.pi,256)+np.pi)%(2*np.pi)-np.pi).astype('f')
        return np.argsort(np.minimum(.5*(np.roll(d,offset,axis=1)/.35)**2,20),kind='stable')[:,:64]
    with np.load(ROOT/f'data/processed/selection_v5/k64_s{s}.npz') as f:
        orig=f['order'][-len(ix):]
        np.testing.assert_array_equal(pool(head),orig)
    def excluded(o):
        return p.max(1)-np.take_along_axis(p,o,1).max(1)>3
    a,b=excluded(orig),excluded(pool(corrected))
    groups=pd.DataFrame(dict(s=s,block=blocks[ix],speed=np.select([speed<.5,speed<3],['low','mid'],'moving'),
        n=1,original=a,held=b,repaired=a&~b,introduced=b&~a))
    tests=[]
    for lag in (1,5,24):
        for warm in (True,False):
            ids=track(profiles.reshape(-1,187,256),lag,warm)[:,27:].reshape(-1,5)
            gap=p.max(1)-np.take_along_axis(p,ids,1).max(1)
            tests.append(dict(s=s,lag=lag,init='sweep' if warm else 'fixed',n=len(p),
                              hit=100*(gap<=3).mean(),loss=gap.mean(dtype=float)))
    return groups.groupby(['s','block','speed'],as_index=False).sum(),pd.DataFrame(tests)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    groups,tests=zip(*(audit(s,k) for s,k in zip(range(36,40),(0,1,1,1))))
    a,b=pd.concat(groups),pd.concat(tests)
    assert a.n.sum()==14240 and a.original.sum()==1652
    print(a.groupby('speed').sum(numeric_only=True))
    print(b.groupby(['lag','init'])[['hit','loss']].mean())
    a.to_csv(OUT/'heading.csv',index=False)
    b.to_csv(OUT/'tracking.csv',index=False)
