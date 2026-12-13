"""Matched F14 architecture sensitivity. Fixed common settings, seed 218."""
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
from src.joint_risk_v4 import OUT,CACHE,histories,fit,exchange,c,check
from src.study_v2_families import mine_anchors,scenario_weights
from src.study_v3_f11 import fit_f11_models,predict_f11_components
from src.study_v3_f14_power import fit_f14_models,predict_f14_components,decode_f14,features_b64

CFG = ('common',.5,1.5,'excl',.15,.005)


def design(v,lag,model):
    fn,_,meta = model
    x,d,_,_ = v[0][lag]
    order = c.ranking(d,meta['offset']).astype('uint8')
    base,nbr = fn(v[0][lag])
    return x,order,base,nbr


def main():
    train = {s:histories(s,'train') for s in c.SCENARIOS}
    src = c.digest(Path(__file__))
    for lag in [0,19]:
        pairs = {}
        for s in c.SCENARIOS:
            path = CACHE/f'refit{s}_{lag}.npz'
            receipt = OUT/f'refit{s}_{lag}.json'
            if receipt.exists():
                rec=json.loads(receipt.read_text())
                assert rec['source']==src
                check(path,rec['sha256'])
                continue
            print('fitting',s,lag,flush=True)
            ids = [i for i in c.SCENARIOS if i!=s]
            parts = []
            for i in ids:
                pair = tuple(j for j in ids if j!=i)
                if pair not in pairs:
                    pairs[pair] = fit([train[j] for j in pair],lag)
                x,order,base,_ = design(train[i],lag,pairs[pair])
                parts.append((x,order,base,train[i][2],np.full(len(x),i)))
            x,order,base,p,sc = [np.concatenate(col) for col in zip(*parts)]
            anchors = mine_anchors(p,order,sc,mode='scenario_balanced')
            args = features_b64(x,order,base),p,order,base,anchors,scenario_weights(sc),218
            a = fit_f11_models(*args)
            b = fit_f14_models(*args)
            v = histories(s,'val')
            model = fit([train[i] for i in ids],lag)
            x,order,base,nbr = design(v,lag,model)
            with np.load(CACHE/f'fold{s}_{lag}.npz') as f:
                np.testing.assert_array_equal(base,f['base'])
            xf = features_b64(x,order,base)
            prior = decode_f14(predict_f11_components(a,xf),predict_f14_components(b,xf),
                               CFG,order,base,anchors)
            scores = exchange(model[1],nbr,prior)
            np.savez(path,refit=prior,**scores)
            receipt.write_text(json.dumps(dict(source=src,sha256=c.digest(path),lag=lag,
                sources=ids,seed=218,anchors=list(map(int,anchors)),config=CFG),indent=2))
            print('saved',s,lag,flush=True)


if __name__=='__main__':
    with parallel_backend('threading'),threadpool_limits(limits=1):
        main()
