"""Cross-fit GPS reference choices and learn contextual five-beam substitutions."""
from pathlib import Path
from itertools import combinations
import json
import joblib
import numpy as np
from src import trajectory_v1 as tr
from src.trajectory_v1 import c

OUT = c.ROOT/'results/beyond64_v1'
RADII = (36,44,56,64,80,96,112)
REL = [sign*r for r in RADII for sign in (-1,1)]+[128]
PAIRS = [(-r,r) for r in RADII]+[(123,133),(117,139)]


def generate(order,base,fixed):
    center = order[:,:1].astype(int)
    allowed = np.ones((len(base),256),bool)
    np.put_along_axis(allowed,order,False,axis=1)
    far = np.argsort((base[:,:,None]==order[:,None,:]).argmax(2),axis=1)[:,-2:]
    singles = np.column_stack(((center+REL)%256,np.broadcast_to(fixed,(len(base),8))))
    sets = np.empty((len(base),5*singles.shape[1]+len(PAIRS),5),dtype='uint8')
    for i,beam in enumerate(singles.T):
        ok = allowed[np.arange(len(base)),beam]
        for slot in range(5):
            a = sets[:,5*i+slot]
            a[:] = base
            a[ok,slot] = beam[ok]
    for i,pair in enumerate(PAIRS):
        ids = (center+pair)%256
        ok = np.take_along_axis(allowed,ids,1).all(1)
        a = sets[:,5*singles.shape[1]+i]
        a[:] = base
        a[np.flatnonzero(ok)[:,None],far[ok]] = ids[ok]
    return sets


def features(x,order,base):
    center = order[:,:1].astype(int)
    offsets = (base.astype(int)-center+128)%256-128
    return np.column_stack((x,np.sin(center*np.pi/128),np.cos(center*np.pi/128),offsets)).astype('f')


def anchors(parts):
    remain = []
    for _,order,_,p in parts:
        useful = p-p.max(1,keepdims=True)>=-3
        remain.append(useful[~np.take_along_axis(useful,order,1).any(1)])
    mask = np.concatenate(remain)
    picks = []
    for _ in range(8):
        score = mask.sum(0)
        score[picks] = -1
        j = int(score.argmax())
        picks.append(j)
        mask = mask[~mask[:,j]]
    return picks


def crossfit(pair):
    _,_,offset,base = c.prepare(pair)
    config = dict(offset=offset,base=base)
    train = [tr.design(*c.train(i),tr.raw(i),9,config) for i in pair]
    model = c.model(np.concatenate([a[2] for a in train]),np.concatenate([a[4] for a in train]),500)
    result = {}
    for i in c.SCENARIOS:
        if i in pair:
            continue
        z,d,p = c.train(i)
        ix,_,x,options,_ = tr.design(z,d,p,tr.raw(i),9,config)
        choices = options[np.arange(len(ix)),c.choose(model.predict(x),0.)]
        result[i] = x,c.ranking(d[ix],offset).astype('uint8'),choices,p[ix]
    return result


def sources():
    return {**tr.sources(),'beyond':c.digest(Path(__file__)),
            'protocol64':c.digest(c.ROOT/'paper/BEYOND64_V1.md')}


def main():
    OUT.mkdir(exist_ok=True)
    files = sources()
    cache = {}
    for pair in combinations(c.SCENARIOS,2):
        cache[pair] = crossfit(pair)
        print('Cross-fit',pair,flush=True)
    frozen = {}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i!=s]
        parts = [cache[tuple(k for k in ids if k!=i)][i] for i in ids]
        fixed = anchors(parts)
        data,labels = [],[]
        for x,order,base,p in parts:
            data.append(features(x,order,base))
            opts = generate(order,base,fixed)
            labels.append(np.column_stack((c.outcomes(p,base[:,None,:]),c.outcomes(p,opts))))
        model = c.model(np.concatenate(data),np.concatenate(labels),500)
        path = OUT/f'fold{s}.joblib'
        tmp = path.with_suffix('.tmp')
        joblib.dump(model,tmp)
        tmp.replace(path)
        record = dict(train=ids,n=sum(map(len,data)),fixed=fixed,sha256=c.digest(path))
        path = path.with_suffix('.json')
        path.write_text(json.dumps(record,indent=2))
        frozen[str(s)] = c.digest(path)
        print('Frozen',s,record,flush=True)
    (OUT/'freeze.json').write_text(json.dumps(dict(files=files,folds=frozen),indent=2))


if __name__=='__main__':
    main()
