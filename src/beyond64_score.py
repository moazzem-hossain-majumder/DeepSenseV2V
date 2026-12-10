"""Score frozen substitution policies and audit K64 exclusions."""
from collections import defaultdict
import json
import joblib
import numpy as np
import pandas as pd
from src.beyond64 import c,tr,OUT,REL,sources,generate,features


def choose(pred,sets,base):
    n = len(REL)*5
    cut = n+40
    arms = dict(primary=(slice(None),.005),relative=(np.r_[0:n,cut:pred.shape[1]],.005),
                fixed=(slice(n,cut),.005),single=(slice(0,cut),.005),double=(slice(cut,None),.005),
                zero=(slice(None),0.),strict=(slice(None),.02))
    valid = (sets!=base[:,None,:]).any(2)
    scores = np.where(valid,pred,-np.inf)
    rows = np.arange(len(base))
    for arm,(part,margin) in arms.items():
        ids = np.arange(pred.shape[1])[part]
        j = ids[scores[:,ids].argmax(1)]
        yield arm,np.where((scores[rows,j]>margin)[:,None],sets[rows,j],base)


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert freeze['files']==sources()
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
        model = joblib.load(path)
        config = json.loads((tr.PRIOR/f'fold{s}.json').read_text())
        z,d,p,b,_ = c.data(s,'val')
        with np.load(c.DEST/f'val_{s}.npz') as data:
            raw = data['gps'],data['times'],data['rows']
        ix,_,x,_,_ = tr.design(z,d,p,raw,9,config)
        order = c.ranking(d,config['offset'])
        with np.load(tr.OUT/f'choices{s}.npz') as archive:
            base = archive['shift_9']
        assert (base[:,:,None]==order[:,None,:]).any(2).all()
        excluded = p.max(1)-np.take_along_axis(p,order,1).max(1)>3
        opts = generate(order[ix],base[ix],f['fixed'])
        pred = model.predict(features(x,order[ix],base[ix]))[:,1:]
        picks = dict(gps=base)
        for name,decision in choose(pred,opts,base[ix]):
            ids = base.copy()
            ids[ix] = decision
            picks[name] = ids
        np.savez(OUT/f'choices{s}.npz',**picks)
        ref = p.max(1)-np.take_along_axis(p,base,1).max(1)<=3
        oracle = ref.copy()
        oracle[ix] |= c.outcomes(p[ix],opts).any(1)
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        for name,ids in [*picks.items(),('oracle',base)]:
            assert ids.shape==(len(p),5) and (np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all()
            outside = (~(ids[:,:,None]==order[:,None,:]).any(2)).sum(1)
            assert outside.max()<=2 and np.array_equal(outside,(ids!=base).sum(1))
            gap = p.max(1)-np.take_along_axis(p,ids,1).max(1)
            hit = oracle if name=='oracle' else gap<=3
            counts = []
            for block in blocks:
                m = b==block
                counts.append(int(hit[m].sum()))
                rows.append(dict(scenario=s,block=block,method=name,n=m.sum(),hits=counts[-1],
                    excluded=(m&excluded).sum(),rescued=(m&excluded&hit).sum(),
                    one=(m&(outside==1)).sum(),two=(m&(outside==2)).sum(),
                    gains=(m&hit&~ref).sum(),losses=(m&~hit&ref).sum()))
            samples[name].append(100*np.array(counts)[draws].sum(1)/n[draws].sum(1))
            stats.append(dict(scenario=s,method=name,pct=100*hit.mean(),
                              loss_db=np.nan if name=='oracle' else gap.mean(dtype='d')))
    df = pd.DataFrame(stats)
    result = df.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    assert abs(result.loc['gps','macro']-84.80455770680683)<1e-10
    result['loss_db'] = df.groupby('method').loss_db.mean()
    result['delta_pp'] = result.macro-result.loc['gps','macro']
    for name in result.index:
        delta = np.mean(samples[name],0)-np.mean(samples['gps'],0)
        result.loc[name,['lo','hi']] = np.percentile(delta,[2.5,97.5])
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    result = result.join(blocks.groupby('method')[['one','two','excluded','rescued','gains','losses']].sum())
    result.loc['oracle',['one','two']] = np.nan
    result.to_csv(OUT/'summary.csv')
    print(result.round(5).to_string())
    print(blocks.query("method=='primary'").to_string(index=False))


if __name__=='__main__':
    main()
