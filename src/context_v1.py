"""Fit joint GPS context policies with nested training-only selection."""
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from src.adaptive_width import ranking, SCENARIOS, ROOT, DEST, digest, shard, optimal

OUT = ROOT/'results/context_v1'
GRID = list(product((1500,500),(.015,.005,0.)))


def context(g,t,x,d):
    delta = np.diff(t,axis=1)
    factor = np.cos(np.deg2rad(g[:,-1,0]))
    def xy(p):
        a = np.deg2rad(p-g[:,-1:,:2])*6371000
        a[:,:,1] *= factor[:,None]
        return a
    a,b = xy(g[:,:,:2]),xy(g[:,:,3:5])
    r = np.linalg.norm(b-a,axis=2)
    v = np.diff(a,axis=1)/delta[:,:,None]
    angle = np.arctan2(v[:,:,0],v[:,:,1])
    u = np.exp(1j*angle)
    turn = np.angle(u[:,-1]*u[:,-2].conj())
    dt = t-t.mean(1,keepdims=True)
    fitted = (a*dt[:,:,None]).sum(1)/(dt**2).sum(1)[:,None]
    i = d.argmin(1)
    row = np.arange(len(d))
    side = np.sign(d[row,(i-1)%256]-d[row,(i+1)%256])
    disagreement = np.arctan2(x[:,10],x[:,11])-np.arctan2(x[:,8],x[:,9])
    z = np.column_stack((x[:,4],r[:,-1],x[:,5],(r[:,-1]-r[:,0])/(t[:,-1]-t[:,0]),
        1-np.abs(u.mean(1)),turn,v[:,-1]-fitted,np.sin(disagreement),np.cos(disagreement),
        x[:,2:4],side,d[row,i])).astype('f')
    assert np.isfinite(z).all()
    return z


def data(s,split):
    x,d,p,b = shard(s,split)
    with np.load(DEST/f'{split}_{s}.npz') as f:
        z = context(f['gps'],f['times'],x,d)
    return z,d,p,b,x[:,:16].copy()


@lru_cache(maxsize=4)
def train(s):
    return data(s,'train')[:3]


def candidates(order,base):
    default = order[:,base]
    options = [default,order[:,[0,4,9,14,19]]]
    allowed = np.zeros((len(order),256),bool)
    np.put_along_axis(allowed,order,True,axis=1)
    for step,shift in product((3,5,8,12),(-6,-3,0,3,6)):
        ids = (order[:,:1]+shift+np.arange(-2,3)*step)%256
        ok = np.take_along_axis(allowed,ids,1).all(1)
        options.append(np.where(ok[:,None],ids,default))
    return np.stack(options,axis=1).astype('uint8')


def outcomes(p,options):
    deficit = p.max(1)[:,None]-p[np.arange(len(p))[:,None,None],options].max(2)
    return (deficit<=3).astype('f')


def choose(pred,threshold):
    j = pred.argmax(1)
    return np.where(pred.max(1)>threshold,j,0)


def model(x,y,leaf):
    return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=leaf,max_features=.75,
                               random_state=218,n_jobs=2).fit(x,y-y[:,:1])


def prepare(ids):
    z,d,p = [np.concatenate(items) for items in zip(*(train(s) for s in ids))]
    offset = int(np.take_along_axis(p,(d.argmin(1)[:,None]+np.arange(256))%256,1).mean(0).argmax())
    order = ranking(d,offset)
    base = optimal(np.take_along_axis(p,order[:,:20],1)-p.max(1,keepdims=True)>=-3)
    return z,outcomes(p,candidates(order,base)),offset,base


def inner(pair):
    z,y,o,base = prepare(pair)
    fits = {leaf:model(z,y,leaf) for leaf in (1500,500)}
    result = {}
    for s in SCENARIOS:
        if s in pair:
            continue
        x,d,p = train(s)
        hit = outcomes(p,candidates(ranking(d,o),base))
        pred = {leaf:m.predict(x) for leaf,m in fits.items()}
        result[s] = [float(hit[np.arange(len(x)),choose(pred[l],t)].mean(dtype='d')) for l,t in GRID]
    return result


def sources():
    files = [Path(__file__).resolve(),ROOT/'paper/CONTEXT_V1.md',ROOT/'src/adaptive_width.py',
             ROOT/'src/dev_controls.py',ROOT/'src/conservative_geometry.py',ROOT/'src/dev_export.py',
             *(DEST/f'train_{s}.sha256' for s in SCENARIOS)]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def main():
    OUT.mkdir(exist_ok=True)
    cache = {}
    for s in SCENARIOS:
        ids = [i for i in SCENARIOS if i!=s]
        scores = {}
        for held in ids:
            pair = tuple(i for i in ids if i!=held)
            if pair not in cache:
                cache[pair] = inner(pair)
            scores[held] = cache[pair][held]
        leaf,threshold = GRID[np.mean(list(scores.values()),axis=0).argmax()]
        z,y,o,base = prepare(ids)
        record = dict(train=ids,inner=scores,grid=GRID,leaf=leaf,threshold=threshold,offset=o,base=base.tolist())
        path = OUT/f'fold{s}.joblib'
        tmp = path.with_suffix('.tmp')
        joblib.dump([model(z,y,leaf),model(z[:,:2],y,leaf)],tmp)
        tmp.replace(path)
        record['sha256'] = digest(path)
        (OUT/f'fold{s}.json').write_text(json.dumps(record,indent=2))
        print('Frozen',s,leaf,threshold,flush=True)
    (OUT/'freeze.json').write_text(json.dumps(dict(sources=sources(),
        folds={str(s):digest(OUT/f'fold{s}.json') for s in SCENARIOS}),indent=2))


if __name__=='__main__':
    main()
