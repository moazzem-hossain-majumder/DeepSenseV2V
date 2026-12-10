"""Longer causal GPS histories from the isolated context shards."""
from pathlib import Path
from functools import lru_cache
import json
import joblib
import numpy as np
from src import context_v1 as c

OUT = c.ROOT/'results/trajectory_v1'
PRIOR = c.ROOT/'results/context_ablation_v1'
LENGTHS = (9,13,21)


def histories(g,t,rows,k):
    assert k in LENGTHS and len(g)%187==0
    assert np.all(np.diff(rows[:,-1].reshape(-1,187),axis=1)==1)
    assert np.all(np.diff(rows,axis=1)==2)
    extra = 2*(k-5)
    ix = np.flatnonzero(np.arange(len(g))%187>=extra)
    old = ix[:,None]-np.arange(extra,0,-2)
    assert np.all(old//187==ix[:,None]//187)
    assert np.all(rows[old,0]==rows[ix,:1]-np.arange(extra,0,-2))
    a = np.concatenate((g[old,0],g[ix]),axis=1)
    times = np.concatenate((t[old,0],t[ix]),axis=1)
    assert np.all(np.diff(times,axis=1)>0)
    return ix,a,times


def trajectory(g,t):
    dt = t-t.mean(1,keepdims=True)
    xy = g[:,:,[0,1,3,4]]
    delta = xy-xy[:,-1:]
    vel = (delta*dt[:,:,None]).sum(1)/(dt**2).sum(1)[:,None]
    short = (xy[:,-1]-xy[:,-2])*5
    def angle(v):
        return np.arctan2(v[...,0],v[...,1])
    def predict(v):
        rel = xy[:,-1,:2]-xy[:,-1,2:]+.5*(v[:,:2]-v[:,2:])
        return angle(v[:,:2])-angle(rel)
    turn = angle(vel[:,:2])-angle(short[:,:2])
    diff = predict(vel)-predict(short)
    shift = np.angle(np.exp(1j*diff))*255/(2*np.pi)
    dispersion = 1-np.abs(np.exp(1j*angle(np.diff(xy[:,:,:2],axis=1))).mean(1))
    err = delta-delta.mean(1,keepdims=True)-dt[:,:,None]*vel[:,None,:]
    rms = np.sqrt((err**2).mean((1,2)))/np.maximum(np.linalg.norm(vel,axis=1),1e-7)
    r = np.linalg.norm(xy[:,:,:2]-xy[:,:,2:],axis=2)
    trend = (r[:,-1]-r[:,0])*111195/(t[:,-1]-t[:,0])
    features = np.column_stack((np.sin(turn),np.cos(turn),np.sin(diff),np.cos(diff),
                                dispersion,rms,trend)).astype('f')
    assert np.isfinite(features).all()
    return features,shift


def menu(order,base,shift):
    options = [c.candidates(order,base)]
    allowed = np.zeros((len(order),256),bool)
    np.put_along_axis(allowed,order,True,axis=1)
    for scale in (.5,1.):
        move = np.rint(scale*shift).clip(-16,16).astype(int)
        for step in (3,5,7):
            ids = (order[:,:1]+move[:,None]+np.arange(-2,3)*step)%256
            ok = np.take_along_axis(allowed,ids,1).all(1)
            options.append(np.where(ok[:,None],ids,options[0][:,0])[:,None,:])
    return np.concatenate(options,axis=1).astype('uint8')


@lru_cache(maxsize=4)
def raw(s):
    with np.load(c.DEST/f'train_{s}.npz') as f:
        return f['gps'],f['times'],f['rows']


def design(z,d,p,raw_data,k,meta):
    ix,a,t = histories(*raw_data,k)
    more,shift = trajectory(a,t)
    x = np.delete(z[ix],[0,2],axis=1)
    order = c.ranking(d[ix],meta['offset'])
    opts = menu(order,meta['base'],shift)
    return ix,x,np.column_stack((x,more)),opts,c.outcomes(p[ix],opts)


def sources():
    return {**c.sources(),'trajectory':c.digest(Path(__file__)),
            'protocol':c.digest(c.ROOT/'paper/TRAJECTORY_V1.md'),
            **{str(s):c.digest(PRIOR/f'fold{s}.json') for s in c.SCENARIOS}}


def main():
    OUT.mkdir(exist_ok=True)
    files = sources()
    frozen = {}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i!=s]
        prior = json.loads((PRIOR/f'fold{s}.json').read_text())
        assert prior['train']==ids
        leaf = prior['matched_leaf']
        for k in LENGTHS:
            path = OUT/f'fold{s}_{k}.json'
            if not path.exists():
                parts = [design(*c.train(i),raw(i),k,prior) for i in ids]
                x,long,y = [np.concatenate([v[j] for v in parts]) for j in (1,2,4)]
                models = {key:c.model(a,b,leaf) for key,a,b in
                          [('short',x,y[:,:22]),('features',long,y[:,:22]),('shift',long,y)]}
                tmp = path.with_suffix('.tmp')
                joblib.dump(models,tmp)
                model_path = path.with_suffix('.joblib')
                tmp.replace(model_path)
                tmp.write_text(json.dumps(dict(train=ids,n=len(x),files=files,
                                               sha256=c.digest(model_path)),indent=2))
                tmp.replace(path)
            meta = json.loads(path.read_text())
            assert meta['files']==files and c.digest(path.with_suffix('.joblib'))==meta['sha256']
            frozen[path.name] = c.digest(path)
            print('Frozen',s,k,meta['n'],flush=True)
    (OUT/'freeze.json').write_text(json.dumps(frozen,indent=2))


if __name__=='__main__':
    main()
