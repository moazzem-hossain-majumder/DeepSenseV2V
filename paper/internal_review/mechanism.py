"""Rebuild the revision evidence from public block summaries."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/mechanism_v6'
MET=['hit','apl','severe','utility']
MOTION={'cv':'Segment','ls':'Least squares','accel':'Acceleration','turn':'Turn rate','kalman':'Kalman'}
NAMES={**MOTION,**{'raw_'+k:v+' nearest' for k,v in MOTION.items()},
       'long':'Exchange 2.4 s','full64':'Exchange 64','gps64':'GPS 64','selective':'Gate 0.50',
       'gate0':'Gate 0','gate25':'Gate 0.25','gate75':'Gate 0.75','gate100':'Gate 1.00',
       'check0':'Split positive','check1':'Split one SE'}
for key,label in [('wide','Forest'),('net','MLP'),('inside','Pool forest'),('inside_net','Pool MLP')]:
    for obj in ('hit','mix','power'):
        NAMES[key+'_'+obj]=label+' '+obj


def block_frame(split):
    raw=pd.read_csv(OUT/f'{split}_blocks.csv')
    prev=pd.read_csv(OUT.parent/'selection_v5'/f'{split}_blocks.csv')
    pd.testing.assert_frame_equal(raw.iloc[:len(prev)],prev,check_dtype=False,atol=1e-9)
    assert raw.method.nunique()==48 and set(NAMES)<=set(raw.method)
    assert not raw.duplicated(['s','block','seed','method']).any()
    np.testing.assert_allclose(raw.hit-2*raw.apl,raw.utility,atol=1e-9)
    for name,group in raw.groupby('method'):
        single=name in MOTION or name.startswith(('gps','raw_')) or name in ('mean','winner')
        assert sorted(group.seed.unique())==([0] if single else [7,42,218])
        assert (group.groupby(['s','block']).size()==(1 if single else 3)).all()
    block=raw.groupby(['s','block','n','method'])[MET].mean().unstack()
    assert not block.isna().any().any()
    assert (len(block),block.index.get_level_values('n').to_numpy().sum())==(
        (41,46720) if split=='train' else (11,14240))
    return block


def average(block):
    n=block.index.get_level_values('n')
    den=pd.Series(n,index=block.index).groupby(level=0).sum()
    return block.mul(n,axis=0).groupby(level=0).sum().div(den,axis=0)


def replay(split):
    block=block_frame(split)
    points=average(block)
    table=points.mean().unstack(0)
    source=pd.read_csv(OUT/f'{split}_summary.csv',index_col=0)
    np.testing.assert_allclose(table,source.loc[table.index,table.columns],atol=1e-9)
    winner=table.sort_values(['utility','apl'],ascending=[False,True]).index[0]
    if split=='train':
        rec=json.loads((OUT/'choice.json').read_text())
        assert rec['selected']==winner and rec['coverage']==table.hit.idxmax() and rec['loss']==table.apl.idxmin()
        assert rec['sha256']==hashlib.sha256((OUT/'train_summary.csv').read_bytes()).hexdigest()
    else:
        influence=pd.read_csv(OUT/'influence.csv',dtype={'block':str})
        assert len(influence)==15*48
        for (s,b),g in influence.groupby(['omit','block']):
            keep=block.index.get_level_values(0)!=s
            if b!='all':
                keep=keep|(block.index.get_level_values(1)!=int(b))
            x=average(block[keep]).mean().unstack(0)
            np.testing.assert_allclose(x,g.set_index('method').loc[x.index,x.columns],atol=1e-9)
    return table,winner


def intervals():
    block=block_frame('val')
    oracle=pd.read_csv(OUT/'val_oracle.csv')
    oracle['pool']=oracle.pool.replace({'cv':'cv_pool'})
    ceiling=oracle.set_index(['s','block','n','pool'])[MET].unstack().reindex(block.index)
    assert not ceiling.isna().any().any()
    for key in MET:
        d=ceiling[key][['32','64','128','256']].to_numpy()
        assert ((np.diff(d,axis=1)*(1 if key in ('utility','hit') else -1))>=-1e-9).all()
    frame=pd.concat([block,ceiling],axis=1)
    rng=np.random.default_rng(218)
    draws=[]
    for s,g in frame.groupby(level=0):
        n=g.index.get_level_values('n').to_numpy()
        j=rng.integers(len(n),size=(4000,len(n)))
        w=(j[:,:,None]==np.arange(len(n))).sum(1)*n
        draws.append(w@g.to_numpy()/w.sum(1,keepdims=True))
    samples=pd.DataFrame(np.mean(draws,0),columns=frame.columns)
    points=average(frame).mean()
    saved=pd.read_csv(OUT/'val_intervals.csv')
    rows=[]
    for key in MET:
        names=block[key].columns
        dev=samples[key][names]-points[key][names]
        radius=np.quantile(np.maximum.reduce([dev.sub(dev[k],axis=0).abs().max(axis=1)
                                             for k in ['gps64','full64']]),.95)
        for ref,g in saved[saved.metric==key].groupby('ref'):
            g=g.set_index('method').loc[names]
            diff=points[key][names]-points[key][ref]
            np.testing.assert_allclose(g.delta,diff,atol=1e-8)
            if ref in ('gps64','full64'):
                np.testing.assert_allclose(g.simultaneous_low,diff-radius,atol=1e-8)
                np.testing.assert_allclose(g.simultaneous_high,diff+radius,atol=1e-8)
            v=samples[key][names].sub(samples[key][ref],axis=0)
            np.testing.assert_allclose(g[['low','high']],np.percentile(v,[2.5,97.5],axis=0).T,atol=1e-8)
        pairs=[('long','cv'),('long','full64'),('full64','64'),('selective','64'),
               ('full64','inside_hit'),('check1','selective')]
        for family in ['wide','net']:
            for obj in ['hit','mix','power']:
                pairs.append((family+'_'+obj,('inside' if family=='wide' else 'inside_net')+'_'+obj))
        for a,b in pairs:
            low,high=np.percentile(samples[key][a]-samples[key][b],[2.5,97.5])
            rows.append(dict(metric=key,method=a,ref=b,delta=points[key][a]-points[key][b],low=low,high=high))
    return points.unstack(0).loc[['32','64','128','256','cv_pool']],pd.DataFrame(rows)


def strata():
    raw=pd.concat([pd.read_csv(OUT/f'strata{s}.csv') for s in range(36,40)])
    assert (raw.gains-raw.damage==raw.hits-raw.gps_hits).all()
    assert (raw.recovered<=raw.excluded).all()
    assert (raw.groupby(['seed','variable']).n.sum()==14240).all()
    raw['saving']=(raw.gps_loss-raw.loss)*raw.n
    cols=['n','gps_hits','hits','gains','damage','excluded','recovered','saving']
    def group(keys):
        a=raw.groupby(keys)[cols].sum()/3
        a['change_pp']=100*(a.hits-a.gps_hits)/a.n
        a['saving_db']=a.saving/a.n
        return a.reset_index()
    return group(['s','variable','group']),group(['s','block','variable','group'])


def latex():
    train,choice=replay('train')
    val,_=replay('val')
    lines=[]
    for name,label in NAMES.items():
        if name==choice:
            label=r'\textbf{'+label+'}'
        v=val.loc[name]
        lines.append(f'{label} & {train.loc[name,"utility"]:.2f} & {v.hit:.2f} & {v.apl:.3f} & '
                     f'{v.severe:.2f} & {v.utility:.2f} '+r'\\')
    return '\n'.join(lines)+'\n'


def plot():
    import matplotlib.pyplot as plt
    df=pd.read_csv(OUT/'influence.csv',dtype={'block':str})
    raw=pd.read_csv(OUT/'val_summary.csv',index_col=0)
    val=df.pivot(index=['omit','block'],columns='method',values='utility')
    idx=sorted(val.index,key=lambda x:(x[0],100 if x[1]=='all' else int(x[1])))
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.9),sharey=True)
    labels=[f'{s} / {b}' for s,b in idx]
    for ax,(m,b,title) in zip(axes,[('full64','gps64','Exchange 64 minus GPS 64'),
                                    ('selective','full64','Selective minus Exchange 64')]):
        delta=(val[m]-val[b]).loc[idx]
        full=raw.loc[m,'utility']-raw.loc[b,'utility']
        ax.axvline(0,color='#333',lw=.8)
        ax.axvline(full,color='#965231',lw=1,ls='--')
        for i,((_,k),x) in enumerate(delta.items()):
            ax.plot([full,x],[i,i],color='#9ab2b7',lw=.9)
            ax.plot(x,i,'s' if k=='all' else 'o',color='#174f6a' if k=='all' else '#008373',ms=4)
        ax.set_title(title,size=9)
        ax.set_xlabel('Score difference (points)',fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(len(idx)),labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel('Omitted scenario / block',fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE/'influence.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    oracle,paired=intervals()
    oracle.to_csv(OUT/'limits.csv')
    paired.to_csv(OUT/'paired.csv',index=False)
    scenarios,blocks=strata()
    scenarios.to_csv(OUT/'strata.csv',index=False)
    blocks.to_csv(OUT/'strata_blocks.csv',index=False)
    (HERE/'mechanism_rows.tex').write_text(latex())
    plot()
