"""Refit on fixed nominal horizons. Only GPS histories enter projection."""
import json
from pathlib import Path
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from src import selection_v5 as v

OUT=v.ROOT/'results/mechanism_v6'
CACHE=v.ROOT/'data/processed/mechanism_v6'
SC=v.c.SCENARIOS
SEEDS=v.SEEDS
H=2.4


def gps(s,split):
    data,p,ix,b,margin=v.read(s,split)
    with np.load(v.c.DEST/f'{split}_{s}.npz') as f:
        idx,g,t=v.tr.histories(f['gps'],f['times'],f['rows'],9)
    j=np.searchsorted(idx,ix-19)
    assert np.array_equal(idx[j],ix-19)
    return data,p,g[j],t[j],b


def angle(p):
    return np.arctan2(p[...,0],p[...,1])


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def forecast(pos,vel):
    return wrap(angle(vel[:,0])-angle(pos[:,0]-pos[:,1])+np.pi/4)


def kalman(a,t,h):
    # State [position,velocity] independently for each coordinate.
    n=len(t)
    x=a[:,0].copy()
    u=np.zeros_like(x)
    p=np.broadcast_to(np.diag([1.,400.]),(n,2,2)).copy()
    for i,dt in enumerate(np.diff(t,axis=1).T,1):
        d=dt[:,None,None]
        x+=d*u
        f=np.broadcast_to(np.eye(2),p.shape).copy()
        f[:,0,1]=dt
        acc=np.stack((.5*dt**2,dt),1)
        p=f@p@f.transpose(0,2,1)+4*acc[:,:,None]*acc[:,None,:]
        k=p[:,:,0]/(1+p[:,0,:1])
        err=a[:,i]-x
        x+=k[:,0,None,None]*err
        u+=k[:,1,None,None]*err
        p-=k[:,:,None]*p[:,:1,:]
    return x+h*u,u


def motions(g,t,h=H):
    a=g[:,:,[0,1,3,4]].reshape(len(t),9,2,2)
    a=a-a[:,-1:,:1]
    dt=t-t[:,-1:]
    short=5*(a[:,-1]-a[:,-2])
    center=dt-dt.mean(1,keepdims=True)
    fit=np.einsum('nt,ntij->nij',center,a)/(center**2).sum(1)[:,None,None]
    cv=forecast(a[:,-1]+h*short,short)
    fitted=forecast(a[:,-1]+h*fit,fit)
    z=np.deg2rad(a)*6371000
    z[:,:,:,1]*=np.cos(np.deg2rad(g[:,-1,0]))[:,None,None]
    ls=np.einsum('nt,ntij->nij',center,z)/(center**2).sum(1)[:,None,None]
    matrix=np.stack([np.ones_like(dt),dt,.5*dt**2],2)
    p,u,acc=np.einsum('nkt,ntij->knij',np.linalg.pinv(matrix),z)
    vel=np.diff(z,axis=1)/np.diff(t,axis=1)[:,:,None,None]
    rate=wrap(angle(vel[:,1:])-angle(vel[:,:-1]))/(.5*(t[:,2:]-t[:,:-2]))[:,:,None]
    turn=np.clip(np.median(rate,axis=1),-.6,.6)*h
    speed=np.linalg.norm(vel[:,-1],axis=2)
    heading=angle(vel[:,-1])
    def vector(theta):
        return speed[:,:,None]*np.stack([np.sin(theta),np.cos(theta)],2)
    delta=h*np.sinc(turn/(2*np.pi))[:,:,None]*vector(heading+turn/2)
    choices=dict(cv=cv,ls=forecast(z[:,-1]+h*ls,ls),
        accel=forecast(p+h*u+.5*h*h*acc,u+h*acc),
        kalman=forecast(*kalman(z,t,h)),turn=forecast(z[:,-1]+delta,vector(heading+turn)))
    return choices,wrap(fitted-cv),z,vel


def design(record,h=H):
    (x,_,_),p,g,t,b=record
    a,diff,z,vel=motions(g,t,h)
    x=x.copy()
    x[:,14:16]=np.stack((np.sin(diff),np.cos(diff)),1)
    result={}
    for key,q in a.items():
        d=np.abs(wrap(q.astype('f')[:,None]-np.linspace(-np.pi,np.pi,256))).astype('f')
        y=x.copy()
        i=d.argmin(1)
        r=np.arange(len(i))
        y[:,10]=np.sign(d[r,(i-1)%256]-d[r,(i+1)%256])
        y[:,11]=d[r,i]
        rel=z[:,-5:,0]-z[:,-5:,1]
        tc=t[:,-5:]-t[:,-5:].mean(1,keepdims=True)
        u=np.einsum('nt,ntij->nij',tc,z[:,-5:])/(tc**2).sum(1)[:,None,None]
        phys=forecast(z[:,-1]+h*u,u)
        y[:,6:8]=np.stack([np.sin(phys-q),np.cos(phys-q)],1)
        result[key]=(y,d,diff*255/(2*np.pi))
    return result


def join(a,b):
    return tuple(np.concatenate([i,j]) for i,j in zip(a,b))


def cross(train,s):
    parts=[]
    for j in train:
        if j==s:
            continue
        pair=[train[i] for i in train if i not in (s,j)]
        reg=v.fit_base(pair,64)
        data,p=train[j][:2]
        order,base=v.start(reg,64,data)
        parts.append((data[0],order,base,p,np.full(len(p),j)))
    return [np.concatenate(col) for col in zip(*parts)]


def receipt(name,assets):
    info={p.name:v.c.digest(p) for p in assets}
    info['code']=v.c.digest(Path(__file__))
    (OUT/f'{name}.json').write_text(json.dumps(info,indent=2))


def verified(name):
    f=OUT/f'{name}.json'
    if not f.exists():
        return False
    rec=json.loads(f.read_text())
    v.check(Path(__file__),rec.pop('code'))
    for key,digest in rec.items():
        v.check(CACHE/key,digest)
    return True


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    tr={s:gps(s,'train') for s in SC}
    train={s:design(tr[s]) for s in SC}
    cv={s:(train[s]['cv'],tr[s][1]) for s in SC}
    for s in SC:
        val=design(gps(s,'val'))
        results={}
        for key in train[s]:
            parts=[(train[i][key],tr[i][1]) for i in SC if i!=s]
            reg=v.fit_base(parts,64)
            query=join(train[s][key],val[key])
            o,b=v.start(reg,64,query)
            results[key]=b
            results['raw_'+key]=o[:,:5]
            if key=='cv':
                order,base,x=o,b,query[0]
                results['pool']=order
                joblib.dump(reg,CACHE/f'cv{s}.joblib')
        np.savez(CACHE/f'cv{s}.npz',**results)
        receipt(f'cv{s}',[CACHE/f'cv{s}.{ext}' for ext in ['npz','joblib']])
        bundle=cross(cv,s)
        for seed in SEEDS:
            name=f'long{s}_{seed}'
            if verified(name):
                continue
            print('refitting',name,flush=True)
            model=v.train_components(bundle,seed)
            comp=v.predict_parts(model,v.features_b64(x,order,base))
            ids=v.decode(comp,model[0],order,base)
            joblib.dump(model,CACHE/f'{name}.joblib')
            np.savez(CACHE/f'{name}.npz',long=ids)
            receipt(name,[CACHE/f'{name}.{ext}' for ext in ['npz','joblib']])
            print('saved',name,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
