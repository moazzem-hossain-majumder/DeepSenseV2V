"""Reproduce coverage and mean-loss frontiers from public paired blocks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/joint_v4'
KEYS=['hit','apl','severe']


def pareto(frame):
    h,d=frame.hit.to_numpy(),frame.apl.to_numpy()
    return ~(((h[:,None]>=h)&(d[:,None]<=d))&((h[:,None]>h)|(d[:,None]<d))).any(0)


def points():
    parts=[]
    for version,path in [('test',OUT.parent/'review_v3/blocks.csv'),('development',OUT/'blocks.csv')]:
        data=pd.read_csv(path)
        if version=='test':
            data=data[data.scope=='all'].assign(lag=0,seed=0)
        for (lag,method),g in data.groupby(['lag','method']):
            if method=='nominal_stale':
                continue
            if version=='development' and lag and method=='f14':
                method='archived_stale'
            a=[]
            for s,h in g.groupby('s'):
                values=np.average(h[KEYS],axis=0,weights=h.n)
                a.append(values)
                parts.append([version,lag,method,str(s),*values])
            parts.append([version,lag,method,'macro',*np.mean(a,0)])
    frame=pd.DataFrame(parts,columns=['split','lag','method','scope',*KEYS])
    for _,g in frame.groupby(['split','lag','scope']):
        frame.loc[g.index,'frontier']=pareto(g)
    return frame


def validate():
    data=pd.read_csv(OUT/'blocks.csv')
    for (lag,name,seed),g in data.groupby(['lag','method','seed']):
        assert g.n.sum()==14240 and len(g)==11
        if name.endswith(('_0','_1','_3','_6','_12')) and 'factor' not in name:
            assert g.violations.eq(0).all() and (g.local_apl<=1e-7).all()
    for s in range(36,40):
        for prefix in ('fold','refit'):
            receipt=json.loads((OUT/f'{prefix}{s}_19.json').read_text())
            if prefix=='fold':
                assert min(receipt['train_margin'],receipt['val_margin'])>=1.
            else:
                assert s not in receipt['sources'] and len(receipt['sources'])==3
    summary=pd.read_csv(OUT/'contrasts.csv')
    for (lag,ref_lag,name,ref),reported in summary.groupby(['lag','ref_lag','method','ref']):
        def get(i,key):
            a=data[(data.lag==i)&(data.method==key)]
            return a.groupby(['s','block','n'])[KEYS].mean().reset_index()
        a,b=get(lag,name),get(ref_lag,ref)
        assert a[['s','block','n']].equals(b[['s','block','n']])
        delta=a[KEYS].to_numpy()-b[KEYS].to_numpy()
        rng=np.random.default_rng(218)
        rates,draws=[],[]
        for _,g in a.groupby('s'):
            n=g.n.to_numpy()
            z=delta[g.index]
            j=rng.integers(len(n),size=(4000,len(n)))
            rates.append(np.average(z,axis=0,weights=n))
            draws.append(np.einsum('ij,ijk->ik',n[j],z[j])/n[j].sum(1)[:,None])
        expected=np.vstack([np.mean(rates,0),np.percentile(np.mean(draws,0),[2.5,97.5],axis=0)])
        np.testing.assert_allclose(reported.set_index('stat').loc[['mean','low','high'],
                                    ['d_'+k for k in KEYS]],expected,atol=1e-8)


def age_table():
    data=pd.read_csv(OUT/'contrasts.csv')
    labels={'base':'Trajectory','refit':'Refit exchange','refit_joint_0':'Refit + joint, zero'}
    rows=[]
    for name,label in labels.items():
        g=data[data.method==name]
        a=g[(g.lag==0)&(g.stat=='mean')].iloc[0]
        b=g[(g.lag==19)&(g.ref_lag==0)&(g.ref==name)].set_index('stat')
        m=b.loc['mean']
        rows.append(f"{label} & {a.hit:.2f} & {a.apl:.3f} & {m.hit:.2f} & {m.apl:.3f}"+r' \\')
    return r"""\begin{table}[t]
\caption{Matched development refits. The lag applies during both training and evaluation. Coverage is in percent and deficit in dB. Zero denotes no extra local misses allowed.}
\label{tab:age}
\centering\footnotesize
\begin{tabular}{lrrrr}
\toprule
&\multicolumn{2}{c}{Nominal}&\multicolumn{2}{c}{19 rows earlier}\\
Method & Cover & Loss & Cover & Loss\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table}
"""


def plot(frame):
    plt.rcParams.update({'font.size':7.5,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(1,2,figsize=(7,2.77))
    teal,red,navy='#006c68','#ad461c','#253952'
    for ax,split,title in zip(axes,['test','development'],['Opened test  /  19,631','Development  /  14,240']):
        g=frame[(frame.split==split)&(frame.scope=='macro')&(frame.lag==0)].set_index('method')
        if split=='test':
            ax.scatter(g.apl,g.hit,color='#98a9b3',s=11)
            labels=[('f14','PAE',(-26,-1)),('forest_power','Power forest',(5,-9)),
                    ('winner','Winner count',(5,0)),('gps','GPS',(4,-2)),('mean256','Mean power',(-54,5))]
            ax.set(xlim=(2.1,5.7),ylim=(71.5,85.3))
        else:
            g=g.loc[[k for k in g.index if k.startswith('f14')]]
            for kind,marker,color in [('joint','o',teal),('factor','^',red),('single','s',navy)]:
                v=g[g.index.str.startswith('f14_'+kind)]
                ax.scatter(v.apl,v.hit,color=color,marker=marker,s=15,label=kind.capitalize())
            ax.legend(loc='lower right',frameon=False,fontsize=7)
            labels=[('f14','PAE',(-25,-10)),('f14_joint_0','Joint, zero',(6,4))]
            ax.set(xlim=(1.31,1.86),ylim=(89.9,91.32))
        edge=g[pareto(g)].sort_values('apl')
        ax.plot(edge.apl,edge.hit,color=navy,lw=.85,ls=':',zorder=0)
        for key,label,offset in labels:
            p=g.loc[key]
            ax.scatter(p.apl,p.hit,color=teal if key.startswith('f14') else red,s=22)
            ax.annotate(label,(p.apl,p.hit),xytext=offset,textcoords='offset points',fontsize=7)
        ax.set_title(title,loc='left',weight='bold',fontsize=9)
        ax.set_xlabel('Mean deficit (dB)')
        ax.set_ylabel('Within 3 dB (%)')
        ax.spines[['right','top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.21)
    fig.tight_layout(pad=.8,w_pad=1.3)
    fig.savefig(HERE/'frontier.pdf')


def tradeoff(frame):
    test=frame.query("split=='test'").set_index(['method','scope'])
    a=test.loc['f14',KEYS].astype(float)
    b=test.loc['forest_power',KEYS].astype(float)
    d=(a-b).copy()
    d['break_even']=d.hit/d.apl
    assert (d.hit>0).all() and (d.apl>0).all()
    d.to_csv(OUT/'switch.csv')
    blocks=pd.read_csv(OUT.parent/'review_v3/blocks.csv').query("scope=='all'")
    p=blocks.pivot(index=['s','block','n'],columns='method',values='apl')
    assert (p.f14>p.forest_power).sum()==11
    h=blocks.pivot(index=['s','block','n'],columns='method',values='hit')
    diff=pd.DataFrame(dict(hit=h.f14-h.forest_power,apl=p.f14-p.forest_power)).reset_index()
    rng=np.random.default_rng(218)
    draws=[]
    for _,g in diff.groupby('s'):
        n=g.n.to_numpy()
        j=rng.integers(len(n),size=(4000,len(n)))
        draws.append(np.einsum('ij,ijk->ik',n[j],g[['hit','apl']].to_numpy()[j])/n[j].sum(1)[:,None])
    hdraw,ldraw=np.mean(draws,0).T
    rows=[]
    for weight in [0,1,2,4,6,8,10]:
        lo,hi=np.percentile(hdraw-weight*ldraw,[2.5,97.5])
        rows.append(dict(weight=weight,contrast=d.loc['macro','hit']-weight*d.loc['macro','apl'],low=lo,high=hi))
    pd.DataFrame(rows).to_csv(OUT/'utility.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7,2.65))
    for ax,split,lag,base,other in [
            (axs[0],'test',0,'forest_power','f14'),
            (axs[1],'development',0,'f14','f14_joint_0')]:
        subset=frame[(frame.split==split)&(frame.lag==lag)&(frame.scope!='macro')]
        x=subset.set_index(['method','scope'])
        for s,color in zip(['36','37','38','39'],['#214359','#a74415','#176859','#6c4799']):
            start=x.loc[(base,s)]
            end=x.loc[(other,s)]
            ax.plot([start.apl,end.apl],[start.hit,end.hit],lw=1.1,color=color,label='S'+s)
            for v,marker in [(start,'o'),(end,'^')]:
                ax.scatter(v.apl,v.hit,marker=marker,s=25,color=color,zorder=4)
        ax.set_title('Forest to PAE  /  opened test' if ax==axs[0] else 'PAE to joint, zero  /  development',
                     weight='bold',loc='left',fontsize=8.5)
        ax.set_xlabel('Mean deficit (dB)')
        ax.set_ylabel('Within 3 dB (%)')
        ax.spines[['top','right']].set_visible(False)
        ax.margins(.1)
        ax.grid(alpha=.2)
    axs[0].legend(loc='lower left',frameon=False,fontsize=7)
    fig.tight_layout(pad=.8)
    fig.savefig(HERE/'scenario_tradeoff.pdf')


if __name__=='__main__':
    validate()
    (HERE/'age.tex').write_text(age_table())
    frame=points()
    frame.to_csv(OUT/'frontier.csv',index=False)
    plot(frame)
    tradeoff(frame)
