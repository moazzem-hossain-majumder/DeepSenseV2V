"""Run nested training-only selection and fixed-setting paired omissions."""
from itertools import combinations
import json
from pathlib import Path
import joblib
import numpy as np
from src import context_v1 as ctx

OUT = ctx.ROOT/'results/context_ablation_v1'
GROUPS = dict(full=(),speeds=(0,2),range_rate=(1,3),heading=(4,5),velocity=(6,7),
              disagreement=(8,9),bearing=(10,11),beam_alignment=(12,13))


def subset(x,name):
    return np.delete(x,GROUPS[name],axis=1) if name!='full' else x


def pair_scores(pair):
    z,y,o,base = ctx.prepare(pair)
    held = {}
    for s in ctx.SCENARIOS:
        if s not in pair:
            x,d,p = ctx.train(s)
            held[s] = (x,ctx.outcomes(p,ctx.candidates(ctx.ranking(d,o),base)))
    scores = {s:{} for s in held}
    for name in GROUPS:
        fits = {l:ctx.model(subset(z,name),y,l) for l in (1500,500)}
        for s,(x,hit) in held.items():
            pred = {l:m.predict(subset(x,name)) for l,m in fits.items()}
            scores[s][name] = [float(hit[np.arange(len(x)),ctx.choose(pred[l],t)].mean(dtype='d'))
                               for l,t in ctx.GRID]
    return scores


def select(inner):
    means = np.array([[inner[s][name] for name in GROUPS] for s in inner]).mean(0)
    i,j = np.unravel_index(means.argmax(),means.shape)
    return list(GROUPS)[i],*ctx.GRID[j]


def sources():
    return {**ctx.sources(), 'ablation':ctx.digest(Path(__file__)),
            'protocol':ctx.digest(ctx.ROOT/'paper/CONTEXT_ABLATION_V1.md')}


def main():
    OUT.mkdir(exist_ok=True)
    files = sources()
    scores = {}
    for pair in combinations(ctx.SCENARIOS,2):
        path = OUT/f'inner_{pair[0]}_{pair[1]}.json'
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(files=files,scores=pair_scores(pair)),indent=2))
            tmp.replace(path)
        record = json.loads(path.read_text())
        assert record['files']==files
        scores[pair] = record['scores']
        print('Inner pair complete',pair,flush=True)
    hashes = {}
    for s in ctx.SCENARIOS:
        ids = [i for i in ctx.SCENARIOS if i!=s]
        inner = {i:scores[tuple(k for k in ids if k!=i)][str(i)] for i in ids}
        name,leaf,t = select(inner)
        original = json.loads((ctx.OUT/f'fold{s}.json').read_text())
        for i in ids:
            np.testing.assert_allclose(inner[i]['full'],original['inner'][str(i)],atol=1e-12)
        z,y,o,base = ctx.prepare(ids)
        assert original['train']==ids and o==original['offset'] and base.tolist()==original['base']
        models = {key:ctx.model(subset(z,key),y,original['leaf']) for key in GROUPS}
        if leaf!=original['leaf']:
            models['selected'] = ctx.model(subset(z,name),y,leaf)
        path = OUT/f'fold{s}.joblib'
        tmp = path.with_suffix('.tmp')
        joblib.dump(models,tmp)
        tmp.replace(path)
        meta = dict(train=ids,selected=name,leaf=leaf,threshold=t,matched_leaf=original['leaf'],
                    matched_threshold=original['threshold'],offset=o,base=base.tolist(),sha256=ctx.digest(path))
        path = path.with_suffix('.json')
        path.write_text(json.dumps(meta,indent=2))
        hashes[str(s)] = ctx.digest(path)
        print('Frozen',s,name,leaf,t,flush=True)
    (OUT/'freeze.json').write_text(json.dumps(dict(files=files,folds=hashes),indent=2))


if __name__=='__main__':
    main()
