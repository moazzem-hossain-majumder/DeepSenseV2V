"""Score coverage policies against archived development choices."""
from collections import defaultdict
import json
import joblib
import numpy as np
import pandas as pd
from src.coverage_v1 import OUT, c, inputs, menu, sources


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert sources()==freeze['files']
    prior = c.ROOT/'results/context_ablation_v1'
    old = pd.read_csv(prior/'blocks.csv').set_index(['scenario','block','method'])
    rng = np.random.default_rng(218)
    stats,rows = [],[]
    samples = defaultdict(list)
    for s in c.SCENARIOS:
        path = OUT/f'fold{s}.json'
        assert c.digest(path)==freeze['folds'][str(s)]
        f = json.loads(path.read_text())
        assert f['train']==[i for i in c.SCENARIOS if i!=s]
        path = path.with_suffix('.joblib')
        assert c.digest(path)==f['sha256']
        models = joblib.load(path)
        z,d,p,b,_ = c.data(s,'val')
        order = c.ranking(d,f['offset'])
        options = menu(order,f['base'])
        picks = {'fixed':options[:,f['fixed']]}
        for name,model in models.items():
            pred = model.predict(inputs(z))
            j = c.choose(pred,0 if name=='additive' else f['threshold'])
            picks[name] = options[np.arange(len(p)),j]
            if name=='coverage':
                expanded = j>=22
        with np.load(prior/f'choices{s}.npz') as ref:
            picks.update(full=ref['full'],omit_speeds=ref['speeds'])
        gaps = {}
        for name,ids in picks.items():
            assert ids.shape==(len(p),5) and (np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all()
            assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            gaps[name] = p.max(1)-np.take_along_axis(p,ids,1).max(1)
        np.savez(OUT/f'choices{s}.npz',**picks)
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        primary = gaps['coverage']<=3
        for name,gap in gaps.items():
            hit = gap<=3
            counts = []
            for block in blocks:
                m = b==block
                counts.append(int(hit[m].sum()))
                if name in ('full','omit_speeds'):
                    assert old.loc[(s,block,name),'hits']==counts[-1]
                    assert old.loc[(s,block,name),'n']==m.sum()
                rows.append(dict(scenario=s,block=block,method=name,n=m.sum(),hits=counts[-1],
                    coverage_gains=(m&primary&~hit).sum(),coverage_losses=(m&~primary&hit).sum(),
                    expanded_choices=(m&expanded).sum()))
            samples[name].append(100*np.array(counts)[draws].sum(1)/n[draws].sum(1))
            stats.append(dict(method=name,scenario=s,pct=hit.mean()*100,loss_db=gap.mean(dtype='d')))
    df = pd.DataFrame(stats)
    result = df.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    result['loss_db'] = df.groupby('method').loss_db.mean()
    assert abs(result.loc['omit_speeds','macro']-84.76781772629522)<1e-10
    result['coverage_minus_method_pp'] = result.loc['coverage','macro']-result.macro
    for name in result.index:
        delta = np.mean(samples['coverage'],0)-np.mean(samples[name],0)
        result.loc[name,['lo','hi']] = np.percentile(delta,[2.5,97.5])
    blocks = pd.DataFrame(rows)
    result = result.join(blocks.groupby('method')[['coverage_gains','coverage_losses']].sum())
    result.to_csv(OUT/'summary.csv')
    blocks.to_csv(OUT/'blocks.csv',index=False)
    print(result.round(5).to_string())
    print(blocks.query("method=='omit_speeds'").to_string(index=False))


if __name__=='__main__':
    main()
