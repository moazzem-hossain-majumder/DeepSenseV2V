"""Generate post-lock development decisions without reading validation powers."""
from pathlib import Path
import json
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from src.power_neighbors import c,tr,features

OUT = c.ROOT/'results/constrained_power_v1'
F14 = c.ROOT/'results/study_v3/f14_power_aware_f11'
SEEDS = (218,42,7)
ARMS = ('constrained','strict','free')


def optimize(cost,base):
    """All 5 x 256 swaps. Counts use inclusive success and strict severe loss."""
    rows = np.arange(len(base))
    current = cost[rows[:,None],:,base].transpose(0,2,1)
    initial = current.min(2)
    limits = [(initial>v).sum(1) for v in (3,10)]
    best = {k:initial.sum(1,dtype='d') for k in ARMS}
    picks = {k:base.copy() for k in ARMS}
    for slot in range(5):
        keep = np.delete(current,slot,axis=2).min(2)
        gap = np.minimum(keep[:,:,None],cost)
        total = gap.sum(1,dtype='d')
        total[rows[:,None],base] = np.inf
        bad = (gap>3).sum(1)
        severe = (gap>10).sum(1)
        for k in ('free','constrained','strict'):
            if k!='free':
                total[(bad>limits[0][:,None]-(2 if k=='strict' else 0))|
                      (severe>limits[1][:,None])] = np.inf
            j = total.argmin(1)
            score = total[rows,j]
            ok = score<best[k]
            picks[k][ok] = base[ok]
            picks[k][ok,slot] = j[ok]
            best[k][ok] = score[ok]
    return picks


def library(s):
    ids = [i for i in c.SCENARIOS if i!=s]
    _,_,offset,_ = c.prepare(ids)
    parts = []
    for i in ids:
        z,d,p = c.train(i)
        ix,a,t = tr.histories(*tr.raw(i),9)
        more,_ = tr.trajectory(a,t)
        x = np.column_stack((np.delete(z[ix],[0,2],axis=1),more))
        parts.append((features(x,c.ranking(d[ix],offset)),p[ix]))
    x,p = [np.concatenate(v) for v in zip(*parts)]
    scaler = StandardScaler().fit(x)
    search = NearestNeighbors(n_neighbors=128,algorithm='kd_tree').fit(scaler.transform(x))
    return offset,scaler,search,p.max(1,keepdims=True)-p


def query(s,offset):
    from src.conservative_geometry import observed_geometry,wrap
    path = c.DEST/f'val_{s}.npz'
    assert c.digest(path)==path.with_suffix('.sha256').read_text()
    with np.load(path) as f:
        g,t,rows = f['gps'],f['times'],f['rows']
    ix,a,t9 = tr.histories(g,t,rows,9)
    angle,_,ctx = observed_geometry(g[:,:,:2],g[:,:,3:5],t)
    d = np.abs(wrap(angle.astype('f')[:,None]-np.linspace(-np.pi,np.pi,256))).astype('f')
    more,_ = tr.trajectory(a,t9)
    x = np.zeros((len(ix),19),dtype='f')
    x[:,0] = np.linalg.norm(np.deg2rad(g[ix,-1,3:5]-g[ix,-1,:2])*
                           [6371000,6371000]*np.column_stack((np.ones(len(ix)),np.cos(np.deg2rad(g[ix,-1,0])))),axis=1)
    x[:,8:10] = ctx[ix,2:4]
    x[:,12:] = more
    return ix,features(x,c.ranking(d[ix],offset))


def main():
    OUT.mkdir(exist_ok=True)
    files = [Path(__file__),c.ROOT/'paper/CONSTRAINED_POWER_V1.md',c.ROOT/'src/power_neighbors.py',
             *[F14/f'choices{s}_seed{seed}.npz' for s in c.SCENARIOS for seed in SEEDS],
             *sorted(c.DEST.glob('*.sha256'))]
    hashes = {p.relative_to(c.ROOT).as_posix():c.digest(p) for p in files}
    for s in c.SCENARIOS:
        path = OUT/f'choices{s}.npz'
        if path.exists() and path.with_suffix('.json').exists():
            assert json.loads(path.with_suffix('.json').read_text())==dict(files=hashes,sha256=c.digest(path))
            continue
        offset,scaler,search,cost = library(s)
        ix,x = query(s,offset)
        nbr = search.kneighbors(scaler.transform(x),return_distance=False)
        base = np.stack([np.load(F14/f'choices{s}_seed{seed}.npz')['primary'] for seed in SEEDS])
        picks = {k:base.copy() for k in ARMS}
        # Collapse identical seed decisions on the same history.
        unique,inv = np.unique(np.column_stack((np.tile(np.arange(len(ix)),3),base[:,ix].reshape(-1,5))),
                               axis=0,return_inverse=True)
        output = {k:[] for k in ARMS}
        for batch in np.array_split(unique,1+len(unique)//96):
            for k,v in optimize(cost[nbr[batch[:,0]]],batch[:,1:]).items():
                output[k].append(v)
        for k in ARMS:
            picks[k][:,ix] = np.concatenate(output[k])[inv.ravel()].reshape(3,len(ix),5)
        np.savez(path,**picks)
        path.with_suffix('.json').write_text(json.dumps(dict(files=hashes,sha256=c.digest(path)),indent=2))
        print('Frozen',s,len(unique),flush=True)


if __name__=='__main__':
    main()
