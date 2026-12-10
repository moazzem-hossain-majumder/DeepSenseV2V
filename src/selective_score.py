"""Score frozen selectors and describe gains and losses only after training."""
from collections import defaultdict
import json
import joblib
import numpy as np
import pandas as pd
from src.selective_rgb import OUT, FIELDS, sources, compare, c, tr, rgb


def load(root,hashes,s):
    path = root/f'fold{s}.json'
    assert c.digest(path)==hashes[str(s)]
    meta = json.loads(path.read_text())
    assert meta['train']==[i for i in c.SCENARIOS if i!=s]
    path = path.with_suffix('.joblib')
    assert c.digest(path)==meta['sha256']
    return meta,joblib.load(path)


def switches(models,h,s):
    changed = h[:,2]<5
    shuffled = h.copy()
    shuffled[:,6:] = h[np.random.default_rng(218+s).permutation(len(h)),6:]
    return dict(gps=np.zeros(len(h),bool),both=changed,
                selective=changed&(models['selective'].predict(h)>.005),
                no_visual=changed&(models['no_visual'].predict(h[:,:6])>.005),
                shuffled=changed&(models['selective'].predict(shuffled)>.005),
                margin=changed&(h[:,1]-h[:,0]>.005))


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert freeze['files']==sources()
    prior = json.loads((rgb.OUT/'freeze.json').read_text())
    rng = np.random.default_rng(218)
    stats,rows,diagnostics = [],[],[]
    samples = defaultdict(list)
    for s in c.SCENARIOS:
        meta,models = load(OUT,freeze['folds'],s)
        _,experts = load(rgb.OUT,prior,s)
        config = json.loads((tr.PRIOR/f'fold{s}.json').read_text())
        z,d,p,b,_ = c.data(s,'val')
        with np.load(c.DEST/f'val_{s}.npz') as f:
            raw = f['gps'],f['times'],f['rows']
        ix,_,x,opts,_ = tr.design(z,d,p,raw,9,config)
        idx,time,_ = rgb.visual(s,'val')
        np.testing.assert_array_equal(idx,ix)
        h,g,v = compare(experts,x,time,opts,config['matched_threshold'])
        with np.load(rgb.OUT/f'choices{s}.npz') as ref:
            base,visual = ref['gps'],ref['both']
        np.testing.assert_array_equal(g,base[ix])
        np.testing.assert_array_equal(v,visual[ix])
        masks = switches(models,h,s)
        gap = p.max(1)-np.take_along_axis(p,base,1).max(1)
        vg = p.max(1)-np.take_along_axis(p,visual,1).max(1)
        success = gap<=3
        gain = (~success&(vg<=3))[ix]
        loss = (success&(vg>3))[ix]
        masks['oracle'] = gain
        for j,field in enumerate(FIELDS):
            bucket = h[:,j].astype(int) if j==2 else np.searchsorted(meta['cuts'][j],h[:,j],side='right')
            for group in np.unique(bucket):
                m = masks['both']&(bucket==group)
                if m.any():
                    diagnostics.append(dict(scenario=s,field=field,group=group,n=m.sum(),
                        gains=gain[m].sum(),losses=loss[m].sum(),selected=masks['selective'][m].sum()))
        blocks,n = np.unique(b,return_counts=True)
        draws = rng.integers(len(n),size=(4000,len(n)))
        picks = {}
        for name,mask in masks.items():
            use = np.zeros(len(b),bool)
            use[ix] = mask
            deficit = np.where(use,vg,gap)
            hit = deficit<=3
            if name!='oracle':
                picks[name] = np.where(use[:,None],visual,base)
            counts = []
            for block in blocks:
                m = b==block
                counts.append(int(hit[m].sum()))
                rows.append(dict(scenario=s,block=block,method=name,n=m.sum(),hits=counts[-1],
                                 switches=(use&m).sum(),gains=(hit&~success&m).sum(),losses=(~hit&success&m).sum()))
            samples[name].append(100*np.array(counts)[draws].sum(1)/n[draws].sum(1))
            stats.append(dict(scenario=s,method=name,pct=100*hit.mean(),loss_db=deficit.mean(dtype='d')))
        np.savez(OUT/f'choices{s}.npz',**picks)
    frame = pd.DataFrame(stats)
    result = frame.pivot(index='method',columns='scenario',values='pct')
    result['macro'] = result.mean(axis=1)
    assert abs(result.loc['gps','macro']-84.80455770680683)<1e-10
    result['loss_db'] = frame.groupby('method').loss_db.mean()
    result['delta_pp'] = result.macro-result.loc['gps','macro']
    for name in result.index:
        delta = np.mean(samples[name],0)-np.mean(samples['gps'],0)
        result.loc[name,['lo','hi']] = np.percentile(delta,[2.5,97.5])
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT/'blocks.csv',index=False)
    result = result.join(blocks.groupby('method')[['switches','gains','losses']].sum())
    result.to_csv(OUT/'summary.csv')
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(OUT/'conditions.csv',index=False)
    print(result.round(5).to_string())
    print(diag.groupby(['field','group'])[['n','gains','losses','selected']].sum().to_string())
    print(blocks.groupby(['method','scenario'])[['switches','gains','losses']].sum().loc[['both','selective']])
    

if __name__=='__main__':
    main()
