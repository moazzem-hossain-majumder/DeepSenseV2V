"""Score frozen single omissions and nested selection on the development windows."""
from collections import defaultdict
import json
import joblib
import numpy as np
import pandas as pd
from src.context_ablation import ctx, OUT, GROUPS, sources, subset


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert freeze['files']==sources()
    old = pd.read_csv(ctx.OUT/'blocks.csv').query("method=='joint'").set_index(['scenario','block'])
    rng = np.random.default_rng(218)
    samples = defaultdict(list)
    rows,summary = [],[]
    for s in ctx.SCENARIOS:
        path = OUT/f'fold{s}.json'
        assert ctx.digest(path)==freeze['folds'][str(s)]
        f = json.loads(path.read_text())
        assert f['train']==[i for i in ctx.SCENARIOS if i!=s]
        path = path.with_suffix('.joblib')
        assert ctx.digest(path)==f['sha256']
        models = joblib.load(path)
        z,d,p,b,_ = ctx.data(s,'val')
        order = ctx.ranking(d,f['offset'])
        options = ctx.candidates(order,f['base'])
        picks = {}
        for key in [*GROUPS,'selected']:
            name = f['selected'] if key=='selected' else key
            threshold = f['threshold'] if key=='selected' else f['matched_threshold']
            model = models[key] if key in models else models[name]
            assert model.min_samples_leaf==(f['leaf'] if key=='selected' else f['matched_leaf'])
            j = ctx.choose(model.predict(subset(z,name)),threshold)
            ids = options[np.arange(len(p)),j]
            assert ids.shape==(len(p),5) and np.all(np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0)
            assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            picks[key] = ids
        with np.load(ctx.OUT/f'choices{s}.npz') as ref:
            np.testing.assert_array_equal(picks['full'],ref['joint'])
        np.savez(OUT/f'choices{s}.npz',**picks)
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        base = ctx.outcomes(p,picks['full'][:,None,:])[:,0].astype(bool)
        for key,ids in picks.items():
            label = key if key in ('full','selected') else 'omit_'+key
            gap = p.max(1)-np.take_along_axis(p,ids,axis=1).max(1)
            hit = gap<=3
            counts = []
            for block in blocks:
                m = b==block
                assert old.loc[(s,block),'n']==m.sum() and old.loc[(s,block),'hits']==base[m].sum()
                counts.append(int(hit[m].sum()))
                rows.append(dict(scenario=s,block=block,method=label,n=m.sum(),hits=counts[-1],
                                 gains=(m&hit&~base).sum(),losses=(m&~hit&base).sum()))
            samples[label].append(100*np.array(counts)[draws].sum(1)/n[draws].sum(1))
            summary.append(dict(scenario=s,method=label,pct=hit.mean()*100,loss_db=gap.mean(dtype='d')))
    df = pd.DataFrame(summary)
    result = df.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    assert abs(result.loc['full','macro']-84.75004906665808)<1e-10
    result['delta_pp'] = result.macro-result.loc['full','macro']
    result['loss_db'] = df.groupby('method').loss_db.mean()
    blocks = pd.DataFrame(rows)
    for name in result.index:
        delta = np.mean(samples[name],0)-np.mean(samples['full'],0)
        result.loc[name,['lo','hi']] = np.percentile(delta,[2.5,97.5])
    result = result.join(blocks.groupby('method')[['gains','losses']].sum())
    result.to_csv(OUT/'summary.csv')
    blocks.to_csv(OUT/'blocks.csv',index=False)
    print(result.round(5).to_string())


if __name__=='__main__':
    main()
