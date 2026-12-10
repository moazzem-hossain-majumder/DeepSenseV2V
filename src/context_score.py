"""Paired development evaluation after the four model files have been frozen."""
import json
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from src.context_v1 import OUT, SCENARIOS, sources, digest, data, candidates, ranking, choose
from src.adaptive_width import OUT as PRIOR, actions
from src.dev_export import BASE


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert sources()==freeze['sources']
    rng = np.random.default_rng(218)
    rows,stats = [],[]
    samples = defaultdict(list)
    old = pd.read_csv(PRIOR/'blocks.csv').set_index(['scenario','block','method'])
    for s in SCENARIOS:
        path = OUT/f'fold{s}.json'
        assert digest(path)==freeze['folds'][str(s)]
        f = json.loads(path.read_text())
        assert f['train']==[i for i in SCENARIOS if i!=s]
        path = OUT/f'fold{s}.joblib'
        assert digest(path)==f['sha256']
        full,small = joblib.load(path)
        prior = json.loads((PRIOR/f'fold{s}.json').read_text())['fold']
        assert f['offset']==prior['offset'] and prior['pooled']['20']['ranks']==f['base']
        z,d,p,b,x = data(s,'val')
        order = ranking(d,f['offset'])
        with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref:
            np.testing.assert_array_equal(order,np.argsort(-ref['logits'],axis=1,kind='stable')[:,:64])
            np.testing.assert_array_equal(p,ref['profiles'])
        options = candidates(order,f['base'])
        policies = {name:np.take_along_axis(order,ids,1) for name,ids in actions(x,prior)
                    if name in ('speed_adaptive','distance_20','pooled20')}
        for name,model,inputs in [('joint',full,z),('reduced',small,z[:,:2])]:
            j = choose(model.predict(inputs),f['threshold'])
            policies[name] = options[np.arange(len(z)),j]
        np.savez(OUT/f'choices{s}.npz',**policies)
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        gaps = {}
        for name,ids in policies.items():
            assert ids.shape==(len(z),5) and (np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all()
            assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            gaps[name] = p.max(1)-np.take_along_axis(p,ids,1).max(1)
        for name,gap in gaps.items():
            hit = gap<=3
            counts = []
            for block in blocks:
                m = b==block
                counts.append(int(hit[m].sum()))
                if name in ('speed_adaptive','distance_20','pooled20'):
                    assert counts[-1]==old.loc[(s,block,name),'hits']
                    assert m.sum()==old.loc[(s,block,name),'n']
                joint = gaps['joint']<=3
                rows.append(dict(scenario=s,block=block,method=name,n=int(m.sum()),hits=counts[-1],
                    joint_gains=int((m&joint&~hit).sum()),joint_losses=int((m&~joint&hit).sum())))
            stats.append(dict(scenario=s,method=name,pct=100*hit.mean(),loss_db=gap.mean(dtype='d')))
            samples[name].append(100*np.array(counts)[draws].sum(1)/n[draws].sum(1))
    df = pd.DataFrame(stats)
    result = df.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    result['loss_db'] = df.groupby('method').loss_db.mean()
    for name in result.index:
        diff = np.mean(samples['joint'],0)-np.mean(samples[name],0)
        result.loc[name,'joint_minus_method_pp'] = result.loc['joint','macro']-result.loc[name,'macro']
        result.loc[name,['lo','hi']] = np.percentile(diff,[2.5,97.5])
    result.to_csv(OUT/'summary.csv')
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    print(result.round(5).to_string())
    print(blocks.groupby('method')[['joint_gains','joint_losses','hits']].sum())
    print(blocks[blocks.method=='distance_20'].to_string(index=False))


if __name__=='__main__':
    main()
