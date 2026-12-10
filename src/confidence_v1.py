"""Fit nested confidence gates with paired tree-level coverage differences."""
import json
from itertools import combinations, product
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from src import context_v1 as c

OUT = c.ROOT/'results/confidence_v1'
PRIOR = c.ROOT/'results/context_ablation_v1'
NAMES = ('mix','extra','forest')
GRID = list(product((1.,.5,.25,0.),(.01,.002,0.)))


def features(z):
    return np.delete(z,[0,2],axis=1)


def fit(ids,leaf):
    z,y,o,base = c.prepare(ids)
    x = features(z)
    models = {'fallback':c.model(x,y,leaf)}
    for name,cls in [('extra',ExtraTreesRegressor),('forest',RandomForestRegressor)]:
        models[name] = cls(n_estimators=64,min_samples_leaf=150,max_features=.75,
                           random_state=719,n_jobs=2).fit(x,y-y[:,:1])
    return models,o,base


def proposals(models,z,t):
    x = features(z)
    fallback = c.choose(models['fallback'].predict(x),t)
    rows = np.arange(len(x))
    sums = {}
    for name in ('extra','forest'):
        first = np.zeros((len(x),22))
        second = np.zeros_like(first)
        for tree in models[name].estimators_:
            a = tree.predict(x)
            diff = a-a[rows,fallback,None]
            first += diff
            second += diff**2
        sums[name] = first/64,second/64
    sums['mix'] = tuple((u+v)/2 for u,v in zip(sums['extra'],sums['forest']))
    result = {}
    for name,(mean,square) in sums.items():
        j = mean.argmax(1)
        gain = mean[rows,j]
        sd = np.sqrt(np.maximum(0,square[rows,j]-gain**2))
        result[name] = j,gain,sd
    return fallback,result


def gate(fallback,proposal,index):
    if index<0:
        return fallback
    j,gain,sd = proposal
    k,m = GRID[index]
    return np.where(gain-k*sd>m,j,fallback)


def inner(pair):
    models,o,base = fit(pair,500)
    results = {}
    for s in c.SCENARIOS:
        if s in pair:
            continue
        z,d,p = c.train(s)
        y = c.outcomes(p,c.candidates(c.ranking(d,o),base))
        fallback,options = proposals(models,z,0.)
        row = np.arange(len(z))
        ref = y[row,fallback]
        results[s] = {name:[float((y[row,gate(fallback,opt,i)]-ref).mean(dtype='d'))
                             for i in range(len(GRID))] for name,opt in options.items()}
    return results


def select(scores):
    gains = np.array([[v[name] for name in NAMES] for v in scores]).mean(0)
    gates = {name:int(np.argmax(np.r_[0,g])-1) for name,g in zip(NAMES,gains)}
    best = NAMES[int(gains.max(1).argmax())] if gains.max()>0 else 'fallback'
    return best,gates


def sources():
    return {**c.sources(),'confidence':c.digest(Path(__file__)),
            'protocol':c.digest(c.ROOT/'paper/CONFIDENCE_V1.md'),
            **{str(s):c.digest(PRIOR/f'fold{s}.json') for s in c.SCENARIOS}}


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
        print('Inner complete',pair,flush=True)
    hashes = {}
    for s in c.SCENARIOS:
        ids = [i for i in c.SCENARIOS if i!=s]
        scores = [cache[tuple(k for k in ids if k!=i)][str(i)] for i in ids]
        best,gates = select(scores)
        old = json.loads((PRIOR/f'fold{s}.json').read_text())
        models,o,base = fit(ids,old['matched_leaf'])
        assert ids==old['train'] and o==old['offset'] and base.tolist()==old['base']
        path = OUT/f'fold{s}.joblib'
        tmp = path.with_suffix('.tmp')
        joblib.dump(models,tmp)
        tmp.replace(path)
        meta = dict(train=ids,primary=best,gates=gates,grid=GRID,scores=scores,
                    threshold=old['matched_threshold'],offset=o,base=base.tolist(),sha256=c.digest(path))
        path = path.with_suffix('.json')
        path.write_text(json.dumps(meta,indent=2))
        hashes[str(s)] = c.digest(path)
        print('Frozen',s,best,gates,flush=True)
    (OUT/'freeze.json').write_text(json.dumps(dict(files=files,folds=hashes),indent=2))


if __name__=='__main__':
    main()
