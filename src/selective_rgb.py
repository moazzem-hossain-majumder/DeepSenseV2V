"""Cross-fitted GPS versus RGB switching with training-only gate targets."""
import json
from itertools import combinations
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from src import temporal_rgb as rgb
from src.temporal_rgb import tr,c

OUT = c.ROOT/'results/selective_rgb_v1'
FIELDS = ('gps_preference','rgb_preference','shared_beams','range','angle_change',
          'heading_dispersion','visual_change','camera_disparity')


def compare(models,x,time,options,t):
    a = models['gps'].predict(x)
    b = models['both'].predict(np.column_stack((x,time.reshape(len(x),-1))))
    i,j = c.choose(a,t),c.choose(b,t)
    r = np.arange(len(x))
    g,v = options[r,i],options[r,j]
    overlap = (g[:,:,None]==v[:,None,:]).any(2).sum(1)
    change = time[:,:,0]
    signals = np.column_stack((a[r,i]-a[r,j],b[r,j]-b[r,i],overlap,x[:,0],
                              np.abs(np.arctan2(x[:,14],x[:,15])),x[:,2],
                              change.mean(1),np.abs(change[:,0]-change[:,1])))
    assert np.isfinite(signals).all()
    return signals,g,v


def part(s,meta):
    ix,_,x,opts,y = tr.design(*c.train(s),tr.raw(s),9,meta)
    idx,time,_ = rgb.training_visual(s)
    np.testing.assert_array_equal(ix,idx)
    return x,time,opts,y


def pair_fit(pair):
    _,_,o,base = c.prepare(pair)
    meta = dict(offset=o,base=base)
    items = [part(s,meta) for s in pair]
    x,time,_,y = [np.concatenate(values) for values in zip(*items)]
    models = dict(gps=c.model(x,y,500),both=c.model(np.column_stack((x,time.reshape(len(x),-1))),y,500))
    results = {}
    for s in c.SCENARIOS:
        if s in pair:
            continue
        x,time,opts,_ = part(s,meta)
        signals,g,v = compare(models,x,time,opts,0.)
        p = c.train(s)[2]
        p = p[np.arange(len(p))%187>=8]
        hit = c.outcomes(p,np.stack((g,v),axis=1))
        results[s] = np.column_stack((signals,hit[:,1]-hit[:,0]))
    return results


def gate_data(s,cache):
    ids = [i for i in c.SCENARIOS if i!=s]
    return [cache[tuple(k for k in ids if k!=held)][held] for held in ids]


def sources():
    return {**rgb.sources(),'gate':c.digest(Path(__file__)),
            'gate_protocol':c.digest(c.ROOT/'paper/SELECTIVE_RGB_V1.md'),
            'rgb_freeze':c.digest(rgb.OUT/'freeze.json')}


def main():
    OUT.mkdir(exist_ok=True)
    files = sources()
    cache = {}
    for pair in combinations(c.SCENARIOS,2):
        cache[pair] = pair_fit(pair)
        print('Cross-fit',pair,flush=True)
    hashes = {}
    for s in c.SCENARIOS:
        groups = gate_data(s,cache)
        changed = [g[g[:,2]<5] for g in groups]
        data = np.concatenate(changed)
        weights = np.concatenate([np.full(len(g),1/len(g)) for g in changed if len(g)])
        models = {}
        for name,n in [('selective',8),('no_visual',6)]:
            models[name] = ExtraTreesRegressor(n_estimators=128,min_samples_leaf=100,max_features=.75,
                                random_state=218,n_jobs=2).fit(data[:,:n],data[:,-1],sample_weight=weights)
        path = OUT/f'fold{s}.joblib'
        tmp = path.with_suffix('.tmp')
        joblib.dump(models,tmp)
        tmp.replace(path)
        record = dict(train=[i for i in c.SCENARIOS if i!=s],changed=[len(g) for g in changed],
                      gains=int((data[:,-1]>0).sum()),losses=int((data[:,-1]<0).sum()),
                      cuts=np.quantile(data[:,:8],[1/3,2/3],axis=0).T.tolist(),sha256=c.digest(path))
        path = path.with_suffix('.json')
        path.write_text(json.dumps(record,indent=2))
        hashes[str(s)] = c.digest(path)
        print('Frozen',s,len(data),record['gains'],record['losses'],flush=True)
    (OUT/'freeze.json').write_text(json.dumps(dict(files=files,folds=hashes),indent=2))


if __name__=='__main__':
    main()
