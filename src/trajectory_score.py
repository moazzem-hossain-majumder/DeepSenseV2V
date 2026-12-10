"""Paired validation of frozen temporal policies with and without warm-up."""
import json
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from src.trajectory_v1 import c, OUT, PRIOR, LENGTHS, sources, design


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    files = sources()
    assert len(freeze)==12
    old = pd.read_csv(PRIOR/'blocks.csv').query("method=='omit_speeds'").set_index(['scenario','block'])
    rows,stats = [],[]
    samples = defaultdict(list)
    rng = np.random.default_rng(218)
    for s in c.SCENARIOS:
        meta = json.loads((PRIOR/f'fold{s}.json').read_text())
        z,d,p,b,_ = c.data(s,'val')
        with np.load(c.DEST/f'val_{s}.npz') as data:
            raw = data['gps'],data['times'],data['rows']
        with np.load(PRIOR/f'choices{s}.npz') as saved:
            base = saved['speeds']
        order = c.ranking(d,meta['offset'])
        picks = {'baseline':base}
        for k in LENGTHS:
            path = OUT/f'fold{s}_{k}.json'
            assert c.digest(path)==freeze[path.name]
            f = json.loads(path.read_text())
            assert f['files']==files and f['train']==[i for i in c.SCENARIOS if i!=s]
            path = path.with_suffix('.joblib')
            assert c.digest(path)==f['sha256']
            ix,x,long,opts,_ = design(z,d,p,raw,k,meta)
            for key,m in joblib.load(path).items():
                j = c.choose(m.predict(x if key=='short' else long),meta['matched_threshold'])
                ids = base.copy()
                ids[ix] = opts[np.arange(len(ix)),j]
                picks[f'{key}_{k}'] = ids
        np.savez(OUT/f'choices{s}.npz',**picks)
        blocks = np.unique(b)
        draws = rng.integers(len(blocks),size=(4000,len(blocks)))
        ref = p.max(1)-np.take_along_axis(p,base,axis=1).max(1)<=3
        for name,ids in picks.items():
            assert ids.shape==(len(p),5) and (np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all()
            assert (ids[:,:,None]==order[:,None,:]).any(2).all()
            gap = p.max(1)-np.take_along_axis(p,ids,axis=1).max(1)
            hit = gap<=3
            for scope,warmup in [('all',0),('common',32)]:
                eligible = np.arange(len(p))%187>=warmup
                n,counts = [],[]
                for block in blocks:
                    m = (b==block)&eligible
                    counts.append(int(hit[m].sum()))
                    n.append(m.sum())
                    if scope=='all':
                        assert old.loc[(s,block),'n']==m.sum() and old.loc[(s,block),'hits']==ref[m].sum()
                    rows.append(dict(scope=scope,scenario=s,block=block,method=name,n=m.sum(),hits=counts[-1],
                                     gains=(m&hit&~ref).sum(),losses=(m&~hit&ref).sum()))
                samples[scope,name].append(100*np.array(counts)[draws].sum(1)/np.array(n)[draws].sum(1))
                stats.append(dict(scope=scope,method=name,scenario=s,pct=hit[eligible].mean()*100,
                                  loss_db=gap[eligible].mean(dtype='d')))
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    for scope,df in pd.DataFrame(stats).groupby('scope'):
        result = df.pivot(index='method',columns='scenario',values='pct')
        result['macro'] = result.mean(axis=1)
        result['loss_db'] = df.groupby('method').loss_db.mean()
        if scope=='all':
            assert abs(result.loc['baseline','macro']-84.76781772629522)<1e-10
        result['delta_pp'] = result.macro-result.loc['baseline','macro']
        for name in result.index:
            for label,refname in [('base','baseline'),('matched','short_'+name.split('_')[-1] if name!='baseline' else name)]:
                delta = np.mean(samples[scope,name],0)-np.mean(samples[scope,refname],0)
                result.loc[name,[label+'_lo',label+'_hi']] = np.percentile(delta,[2.5,97.5])
                if label=='matched':
                    result.loc[name,'vs_short'] = result.loc[name,'macro']-result.loc[refname,'macro']
        result = result.join(blocks[blocks.scope==scope].groupby('method')[['gains','losses']].sum())
        result.to_csv(OUT/f'{scope}.csv')
        print(scope,result.round(5).to_string() if scope=='all' else result[['macro','delta_pp']].round(5).to_string())


if __name__=='__main__':
    main()
