"""Evaluate frozen gate choices, counting changes of unordered beam sets."""
import json
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from src.confidence_v1 import OUT, PRIOR, sources, c, gate, proposals, select


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert sources()==freeze['files']
    old = pd.read_csv(PRIOR/'blocks.csv').query("method=='omit_speeds'").set_index(['scenario','block'])
    rng = np.random.default_rng(218)
    samples = defaultdict(list)
    rows,stats = [],[]
    for s in c.SCENARIOS:
        path = OUT/f'fold{s}.json'
        assert c.digest(path)==freeze['folds'][str(s)]
        f = json.loads(path.read_text())
        assert f['train']==[i for i in c.SCENARIOS if i!=s]
        assert select(f['scores'])==(f['primary'],f['gates'])
        path = path.with_suffix('.joblib')
        assert c.digest(path)==f['sha256']
        models = joblib.load(path)
        z,d,p,b,_ = c.data(s,'val')
        order = c.ranking(d,f['offset'])
        options = c.candidates(order,f['base'])
        fallback,opts = proposals(models,z,f['threshold'])
        actions = {'fallback':fallback}
        for name,opt in opts.items():
            actions[name] = gate(fallback,opt,f['gates'][name])
            actions[name+'_raw'] = opt[0]
        actions['primary'] = actions[f['primary']]
        # Secondary diagnostic. Require a positive disagreement penalty.
        strict_name,strict_idx = max(((name,i) for name in ('mix','extra','forest') for i in range(9)),
            key=lambda pair:sum(v[pair[0]][pair[1]] for v in f['scores']))
        print('Strict gate',s,strict_name,strict_idx)
        actions['strict'] = gate(fallback,opts[strict_name],strict_idx)
        picks = {k:options[np.arange(len(z)),v] for k,v in actions.items()}
        with np.load(PRIOR/f'choices{s}.npz') as archive:
            np.testing.assert_array_equal(picks['fallback'],archive['speeds'])
        np.savez(OUT/f'choices{s}.npz',**picks)
        base = picks['fallback']
        ref = p.max(1)-np.take_along_axis(p,base,1).max(1)<=3
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        for name,ids in picks.items():
            assert ids.shape==(len(p),5) and (np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all()
            assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            switch = (np.sort(ids,axis=1)!=np.sort(base,axis=1)).any(1)
            gap = p.max(1)-np.take_along_axis(p,ids,1).max(1)
            hit = gap<=3
            counts = []
            for block in blocks:
                m = b==block
                assert old.loc[(s,block),'n']==m.sum() and old.loc[(s,block),'hits']==ref[m].sum()
                counts.append(int(hit[m].sum()))
                rows.append(dict(scenario=s,block=block,method=name,n=m.sum(),hits=counts[-1],
                    switches=(m&switch).sum(),gains=(m&hit&~ref).sum(),losses=(m&~hit&ref).sum()))
            samples[name].append(100*np.array(counts)[draws].sum(1)/n[draws].sum(1))
            stats.append(dict(method=name,scenario=s,pct=100*hit.mean(),loss_db=gap.mean(dtype='d')))
    df = pd.DataFrame(stats)
    result = df.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    result['loss_db'] = df.groupby('method').loss_db.mean()
    assert abs(result.loc['fallback','macro']-84.76781772629522)<1e-10
    result['delta_pp'] = result.macro-result.loc['fallback','macro']
    for name in result.index:
        delta = np.mean(samples[name],0)-np.mean(samples['fallback'],0)
        result.loc[name,['lo','hi']] = np.percentile(delta,[2.5,97.5])
    blocks = pd.DataFrame(rows)
    result = result.join(blocks.groupby('method')[['switches','gains','losses']].sum())
    result.to_csv(OUT/'summary.csv')
    blocks.to_csv(OUT/'blocks.csv',index=False)
    print(result.round(6).to_string())
    print(blocks.query("method=='primary'").to_string(index=False))


if __name__=='__main__':
    main()
