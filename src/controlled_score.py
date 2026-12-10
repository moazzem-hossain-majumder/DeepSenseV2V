"""Score frozen development models and save paired descriptive block comparisons."""
import json
import numpy as np
import pandas as pd
import torch
from src.controlled_v1 import OUT, JOBS, freeze, checkpoint, network
from src.dev_controls import validation, SPREAD, SCENARIOS
from src.dev_export import ROOT, digest


def deficit(gap,ids):
    return -np.take_along_axis(gap,np.broadcast_to(ids,(len(gap),5)),1).max(1)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    key = freeze()
    assert all(checkpoint(s,*j).exists() for s in SCENARIOS for j in JOBS)
    ref = pd.read_csv(ROOT/'results/swin_comparison_v1/stage299/block_summary.csv')
    ref = ref.query("split=='pooled' and arm=='gps' and seed==42")
    rng = np.random.default_rng(218)
    details, summaries, folds = [], [], {}
    hashes = {}
    for s in SCENARIOS:
        first = torch.load(checkpoint(s,*JOBS[0]),weights_only=True)
        x,g,b = validation(s,first['offset'])
        blocks,n = np.unique(b,return_counts=True)
        assert dict(zip([f'{s}:{i}' for i in blocks],n))==dict(ref[ref.scenario==s].set_index('block_key').n)
        folds[s] = dict(offset=first['offset'],train=first['train_n'],val=len(b),fixed=first['fixed'])
        values = {'spread':[deficit(g,SPREAD)],'contiguous':[deficit(g,range(5))],
                  'fixed':[deficit(g,first['fixed'])],'ceiling20':[-g.max(1)]}
        choices = {}
        for seed,kind,arm in JOBS:
            path = checkpoint(s,seed,kind,arm)
            hashes[path.name] = digest(path)
            saved = torch.load(path,weights_only=True)
            assert saved['key']==key and saved['offset']==first['offset']
            model = network()
            model.load_state_dict(saved['state'])
            inputs = (torch.from_numpy(x)-saved['mean'])/saved['std']
            if arm=='gps':
                inputs[:,16:] = 0
            z = model.eval()(inputs).numpy()
            assert np.isfinite(z).all()
            ids = np.argsort(-z,axis=1,kind='stable')[:,:5]
            name = kind+'_'+arm
            choices[f'{name}_{seed}'] = ids.astype('uint8')
            values.setdefault(name,[]).append(deficit(g,ids))
        np.savez(OUT/f'choices_{s}.npz',**choices)
        draws = rng.integers(len(n),size=(4000,len(n)))
        for name,rows in values.items():
            for seed,row in zip([42,7,13] if len(rows)>1 else [0],rows):
                for block in blocks:
                    part = row[b==block]
                    details.append(dict(scenario=s,block=int(block),seed=seed,method=name,n=len(part),
                                        successes=int((part<=3).sum()),loss_db=float(part.mean())))
            success = (np.array(rows)<=3).mean(0)*100
            totals = np.array([success[b==v].sum() for v in blocks])
            samples = totals[draws].sum(1)/n[draws].sum(1)
            summaries.append((name,s,success.mean(),np.mean(rows,dtype='d'),samples))
    df = pd.DataFrame(summaries,columns=['method','scenario','rate','loss_db','samples'])
    result = df.pivot(index='method',columns='scenario',values='rate')
    result['macro_pct'] = result.mean(axis=1)
    assert abs(result.loc['spread','macro_pct']-83.031691)<1e-5
    result['loss_db'] = df.groupby('method').loss_db.mean()
    samples = df.groupby('method').samples.apply(lambda a:np.stack(list(a)).mean(0))
    for name in result.index:
        comparisons = [('spread','spread')]
        if name.endswith('_rgb'):
            comparisons.append(('gps',name[:-3]+'gps'))
        if '_' in name:
            comparisons.append(('ce','ce_'+name.split('_')[-1]))
        for label,base in comparisons:
            result.loc[name,label+'_diff_pp'] = result.loc[name,'macro_pct']-result.loc[base,'macro_pct']
            result.loc[name,[label+'_lo',label+'_hi']] = np.percentile(samples[name]-samples[base],[2.5,97.5])
    pd.DataFrame(details).to_csv(OUT/'blocks.csv',index=False)
    result.to_csv(OUT/'summary.csv')
    (OUT/'evaluation.json').write_text(json.dumps(dict(folds=folds,checkpoints=hashes,
         scorer=digest(ROOT/'src/controlled_score.py')),indent=2))
    print(result.iloc[:,:9].round(3).to_string())


if __name__=='__main__':
    main()
