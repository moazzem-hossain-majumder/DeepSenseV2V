"""Descriptive paired uncertainty, acquisition costs and conditional SNR calculations."""
import numpy as np
import pandas as pd
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'results/feedback_v8'
MET=['hit','loss','severe','score']


def paired(raw,selected):
    rng=np.random.default_rng(218)
    rows=[]
    for key,part in raw.groupby('group'):
        frame=part.groupby(['s','block','n','method'])[MET].mean().unstack()
        assert not frame.isnull().any().any()
        point,draws=[],[]
        for s,g in frame.groupby(level=0):
            n=g.index.get_level_values('n').to_numpy()
            point.append(n@g.to_numpy()/n.sum())
            j=rng.integers(len(n),size=(4000,len(n)))
            w=(j[:,:,None]==np.arange(len(n))).sum(1)*n
            draws.append(w@g.to_numpy()/w.sum(1,keepdims=True))
        p=pd.Series(np.mean(point,0),index=frame.columns)
        boot=pd.DataFrame(np.mean(draws,0),columns=frame.columns)
        refs=sorted({'held','cold24',selected})
        for m in MET:
            errors=boot[m]-p[m]
            r=np.quantile(np.maximum.reduce([errors.sub(errors[k],axis=0).abs().max(axis=1)
                                              for k in refs]),.95)
            for ref in refs:
                diff=p[m]-p[m][ref]
                lo,hi=np.percentile(boot[m].sub(boot[m][ref],axis=0),[2.5,97.5],axis=0)
                for i,(name,a) in enumerate(diff.items()):
                    rows.append(dict(group=key,metric=m,ref=ref,method=name,delta=a,
                         low=lo[i],high=hi[i],sim_low=a-r,sim_high=a+r))
    return pd.DataFrame(rows)


def link():
    from src.replay_v8 import load,CACHE,SC,track,joblib,deficit
    rows=[]
    for s in SC:
        d=load(s,'test')
        p=d['power']
        default=joblib.load(CACHE/f'fold{s}.joblib')[0]
        extended=np.array([*default,*sorted(set(range(256))-set(default))])
        with np.load(CACHE/f'test_{s}.npz') as f:
            policies={key:(f[key],5) for key in f.files}
        for k in [1,3,10,64]:
            policies[f'cold24k{k}_0']=(track(d,24,extended,'cold',k),k)
        # Variable-budget GPS rule uses only ordered lookup choices before probing.
        ids=policies['conditional_0'][0]
        budget=np.where(d['uncertain'],5,3)
        adaptive=p.max(1)-np.where(np.arange(5)<budget[:,None],np.take_along_axis(p,ids,1),-np.inf).max(1)
        for snr in (5,10,15,20,25):
            rows.append(dict(s=s,method='adaptive',seed=0,snr=snr,probes=budget.mean(),
                             eta=(np.log2(1+10**((snr-adaptive.astype(float))/10))*(1-.001*budget)).mean(),
                             outage=100*(adaptive>snr).mean()))
        for key,(ids,k) in policies.items():
            method,seed=key.rsplit('_',1)
            gap=(p.max(1)-np.take_along_axis(p,ids,1).max(1)).astype(float)
            lag=int(method[4:]) if method.startswith('warm') else 0
            budget=k+(256-k)*lag*len(d['starts'])/len(d['p'])
            for snr in (5,10,15,20,25):
                eta=np.log2(1+10**((snr-gap)/10))*(1-.001*budget)
                rows.append(dict(s=s,method=method,seed=seed,snr=snr,probes=budget,
                                 eta=eta.mean(),outage=100*(gap>snr).mean()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    selected=json.loads((OUT/'choice.json').read_text())['selected']
    paired(pd.read_csv(OUT/'test_blocks.csv'),selected).to_csv(OUT/'paired.csv',index=False)
    link().to_csv(OUT/'link.csv',index=False)
