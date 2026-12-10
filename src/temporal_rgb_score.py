"""Score frozen matched RGB arms against the original trajectory decisions."""
from collections import defaultdict
import json
import joblib
import pandas as pd
import numpy as np
from src.temporal_rgb import OUT, c, tr, visual, augment, sources


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    files = sources()
    rng = np.random.default_rng(218)
    rows,stats = [],[]
    samples = defaultdict(list)
    for s in c.SCENARIOS:
        path = OUT/f'fold{s}.json'
        assert c.digest(path)==freeze[str(s)]
        meta = json.loads(path.read_text())
        assert meta['files']==files and meta['train']==[i for i in c.SCENARIOS if i!=s]
        path = path.with_suffix('.joblib')
        assert c.digest(path)==meta['sha256']
        models = joblib.load(path)
        prior = json.loads((tr.PRIOR/f'fold{s}.json').read_text())
        z,d,p,b,_ = c.data(s,'val')
        with np.load(c.DEST/f'val_{s}.npz') as f:
            raw = f['gps'],f['times'],f['rows']
        ix,_,x,opts,_ = tr.design(z,d,p,raw,9,prior)
        indices,time,still = visual(s,'val')
        np.testing.assert_array_equal(indices,ix)
        inputs = augment(x,(time,still),s,False)
        pred = {key:model.predict(inputs[key]) for key,model in models.items()}
        pred['average'] = (pred['gps']+pred['both'])/2
        with np.load(tr.OUT/f'choices{s}.npz') as f:
            base = f['shift_9']
        ref = p.max(1)-np.take_along_axis(p,base,1).max(1)<=3
        order = c.ranking(d,prior['offset'])
        blocks = np.unique(b)
        draws = rng.integers(len(blocks),size=(4000,len(blocks)))
        picks = {}
        for key,value in pred.items():
            ids = base.copy()
            ids[ix] = opts[np.arange(len(ix)),c.choose(value,prior['matched_threshold'])]
            if key=='gps':
                np.testing.assert_array_equal(ids,base)
            assert ids.shape==(len(p),5) and np.all(np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0)
            assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            picks[key] = ids
            gap = p.max(1)-np.take_along_axis(p,ids,1).max(1)
            hit = gap<=3
            for scope,skip in [('all',0),('eligible',8)]:
                eligible = np.arange(len(p))%187>=skip
                n,counts = [],[]
                for block in blocks:
                    m = (b==block)&eligible
                    counts.append(int(hit[m].sum()))
                    n.append(m.sum())
                    rows.append(dict(scope=scope,scenario=s,block=block,method=key,n=m.sum(),hits=counts[-1],
                                     gains=(m&hit&~ref).sum(),losses=(m&~hit&ref).sum()))
                samples[scope,key].append(100*np.array(counts)[draws].sum(1)/np.array(n)[draws].sum(1))
                stats.append(dict(scope=scope,method=key,scenario=s,pct=hit[eligible].mean()*100,
                                  loss_db=gap[eligible].mean(dtype='d')))
        np.savez(OUT/f'choices{s}.npz',**picks)
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    for scope,df in pd.DataFrame(stats).groupby('scope'):
        result = df.pivot(index='method',columns='scenario',values='pct')
        result['macro'] = result.mean(axis=1)
        result['loss_db'] = df.groupby('method').loss_db.mean()
        if scope=='all':
            assert abs(result.loc['gps','macro']-84.80455770680683)<1e-10
        result['delta_pp'] = result.macro-result.loc['gps','macro']
        for name in result.index:
            for ref in ['gps','permuted','static']:
                delta = np.mean(samples[scope,name],0)-np.mean(samples[scope,ref],0)
                result.loc[name,[ref+'_lo',ref+'_hi']] = np.percentile(delta,[2.5,97.5])
        result = result.join(blocks[blocks.scope==scope].groupby('method')[['gains','losses']].sum())
        result.to_csv(OUT/f'{scope}.csv')
        print(scope,result.round(5).to_string() if scope=='all' else result[['macro','delta_pp']].round(5).to_string())


if __name__=='__main__':
    main()
