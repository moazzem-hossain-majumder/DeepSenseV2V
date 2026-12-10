"""Nested coverage optimization using only training scenarios."""
import json
from pathlib import Path
from itertools import combinations
import joblib
import numpy as np
from src import context_v1 as c

OUT = c.ROOT/'results/coverage_v1'
RADII = [(4,10,4,10),(4,13,4,13),(5,16,5,16),(5,21,5,21),
         (4,10,5,17),(5,17,4,10),(4,10,6,25),(6,25,4,10),
         (5,12,9,20),(9,20,5,12),(3,7,5,13),(5,13,3,7)]
OFFSETS = np.array([[shift-b,shift-a,shift,shift+d,shift+e]
                    for a,b,d,e in RADII for shift in (0,-3,3)])


def inputs(z):
    return np.delete(z,[0,2],axis=1)


def menu(order,base):
    original = c.candidates(order,base)
    allowed = np.zeros((len(order),256),bool)
    np.put_along_axis(allowed,order,True,axis=1)
    result = np.empty((len(order),len(OFFSETS),5),dtype='uint8')
    for i,delta in enumerate(OFFSETS):
        ids = (order[:,:1]+delta)%256
        ok = np.take_along_axis(allowed,ids,axis=1).all(1)
        result[:,i] = np.where(ok[:,None],ids,original[:,0])
    return np.concatenate([original,result],axis=1)


def targets(p,options):
    useful = p-p.max(1,keepdims=True)>=-3
    hits = useful[np.arange(len(p))[:,None,None],options]
    return hits.any(2).astype('f'),hits.mean(2,dtype='f')


def prepare(ids):
    z,d,p = [np.concatenate(items) for items in zip(*(c.train(s) for s in ids))]
    o = int(np.take_along_axis(p,(d.argmin(1)[:,None]+np.arange(256))%256,1).mean(0).argmax())
    order = c.ranking(d,o)
    base = c.optimal(np.take_along_axis(p,order[:,:20],1)-p.max(1,keepdims=True)>=-3)
    y,add = targets(p,menu(order,base))
    return inputs(z),y,add,o,base


def inner(pair):
    x,y,_,o,base = prepare(pair)
    fits = {l:c.model(x,y,l) for l in (1500,500)}
    scores = {}
    for s in c.SCENARIOS:
        if s in pair:
            continue
        z,d,p = c.train(s)
        hit,_ = targets(p,menu(c.ranking(d,o),base))
        pred = {l:m.predict(inputs(z)) for l,m in fits.items()}
        scores[s] = [float(hit[np.arange(len(z)),c.choose(pred[l],t)].mean(dtype='d')) for l,t in c.GRID]
    return scores


def sources():
    return {**c.sources(),'source':c.digest(Path(__file__)),
            'protocol':c.digest(c.ROOT/'paper/COVERAGE_V1.md')}


def main():
    OUT.mkdir(exist_ok=True)
    files = sources()
    cache = {}
    for pair in combinations(c.SCENARIOS,2):
        path = OUT/f'inner{pair[0]}_{pair[1]}.json'
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(files=files,scores=inner(pair)),indent=2))
            tmp.replace(path)
        record = json.loads(path.read_text())
        assert record['files']==files
        cache[pair] = record['scores']
        print('Completed inner pair',pair,flush=True)
    frozen = {}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i!=s]
        scores = [cache[tuple(j for j in ids if j!=i)][str(i)] for i in ids]
        leaf,t = c.GRID[np.mean(scores,axis=0).argmax()]
        x,y,add,o,base = prepare(ids)
        models = {k:c.model(x,v,leaf) for k,v in [('coverage',y),('original',y[:,:22]),('additive',add)]}
        path = OUT/f'fold{s}.joblib'
        tmp = path.with_suffix('.tmp')
        joblib.dump(models,tmp)
        tmp.replace(path)
        meta = dict(train=ids,grid=c.GRID,scores=scores,leaf=leaf,threshold=t,base=base.tolist(),
                    offset=o,fixed=int(y.sum(0).argmax()),sha256=c.digest(path))
        path = path.with_suffix('.json')
        path.write_text(json.dumps(meta,indent=2))
        frozen[str(s)] = c.digest(path)
        print('Frozen',s,leaf,t,flush=True)
    (OUT/'freeze.json').write_text(json.dumps(dict(files=files,folds=frozen),indent=2))


if __name__=='__main__':
    main()
