"""Score frozen GPS policies on identical validation histories."""
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from src.adaptive_width import OUT, SCENARIOS, WIDTHS, ranking, actions, sources
from src.dev_export import ROOT, BASE, digest
from src.dev_controls import shard


def main():
    frozen = json.loads((OUT/'freeze.json').read_text())
    old = ROOT/'results/controlled_v1'
    previous = json.loads((old/'evaluation.json').read_text())['folds']
    audit = pd.read_csv(old/'paired_audit.csv').set_index(['scenario','block'])
    rows,folds = [],[]
    samples = defaultdict(list)
    rng = np.random.default_rng(218)
    for s in SCENARIOS:
        path = OUT/f'fold{s}.json'
        assert digest(path)==frozen[str(s)]
        record = json.loads(path.read_text())
        assert record['sources']==sources()
        f = record['fold']
        assert f['training']==[i for i in SCENARIOS if i!=s]
        assert f['pooled']['20']['ranks']==previous[str(s)]['fixed']
        assert f['offset']==previous[str(s)]['offset']
        x,d,p,b = shard(s,'val')
        order = ranking(d,f['offset'])
        with np.load(BASE/f'baseline_without{s}_unseen.npz') as ref:
            np.testing.assert_array_equal(order,np.argsort(-ref['logits'],axis=1,kind='stable')[:,:64])
            np.testing.assert_array_equal(p,ref['profiles'])
        gaps = p.max(1,keepdims=True)-np.take_along_axis(p,order,1)
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        policies = dict(actions(x,f))
        base = np.take_along_axis(gaps,policies['pooled20'],1).min(1)<=3
        for block in blocks:
            assert (b==block).sum()==audit.loc[(s,block),'n']
            assert base[b==block].sum()==audit.loc[(s,block),'fixed']
        for k in WIDTHS:
            policies['ceiling'+str(k)] = np.broadcast_to(np.arange(k),(len(x),k))
        for name,ids in policies.items():
            assert len(ids)==len(x) and ids.min()>=0 and ids.max()<64
            assert np.all(np.diff(ids,axis=1)>0)
            if not name.startswith('ceiling'):
                assert ids.shape[1]==5
            deficit = np.take_along_axis(gaps,ids,1).min(1)
            hit = deficit<=3
            widths = np.searchsorted(WIDTHS,ids.max(1)+1)
            hits = []
            for block in blocks:
                m = b==block
                hits.append(int(hit[m].sum()))
                rows.append(dict(scenario=s,block=block,method=name,n=m.sum(),hits=hits[-1],
                    gains=(m&hit&~base).sum(),losses=(m&~hit&base).sum(),
                    **{f'width{k}':(m&(widths==j)).sum() for j,k in enumerate(WIDTHS)}))
            samples[name].append(100*np.array(hits)[draws].sum(1)/n[draws].sum(1))
            folds.append(dict(method=name,scenario=s,pct=100*hit.mean(),loss_db=deficit.mean(dtype='d')))
    frame = pd.DataFrame(folds)
    result = frame.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    result['loss_db'] = frame.groupby('method').loss_db.mean()
    assert abs(result.loc['pooled20','macro']-84.16667434833525)<1e-8
    for ref in ['pooled20','pooled64','speed_20','distance_20']:
        result[ref+'_diff'] = result.macro-result.loc[ref,'macro']
        for name in result.index:
            delta = np.mean(samples[name],0)-np.mean(samples[ref],0)
            result.loc[name,[ref+'_lo',ref+'_hi']] = np.percentile(delta,[2.5,97.5])
    result.to_csv(OUT/'summary.csv')
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    print(result.iloc[:,:9].round(4).to_string())
    print(result.loc['speed_adaptive'].tail(9))
    print(blocks.groupby('method').sum().loc[['speed_adaptive','distance_adaptive']].to_string())


if __name__=='__main__':
    main()
