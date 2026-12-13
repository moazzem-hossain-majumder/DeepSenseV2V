"""Independent public block replay. Does not import training or scoring code."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/selection_v5'
LABELS={**{f'{key}{k}':f'{desc} {k}' for k in (32,64,128,256) for key,desc in
           [('gps','GPS'),('simple','Reduced'),('full','Exchange')] if k<256 or key=='gps'},
        'winner':'Winner count','mean':'Linear power','forest_hit':'Forest coverage',
        'forest_mix':'Forest mixed','forest_power':'Forest power','single':'Single',
        'joint':'Joint','approx':'Approximate','selective':'Selective'}
METRICS=['hit','apl','utility','severe']


def replay(split):
    raw=pd.read_csv(OUT/f'{split}_blocks.csv')
    assert set(raw.method)==set(LABELS)
    assert not raw.duplicated(['method','s','block','seed']).any()
    np.testing.assert_allclose(raw.hit-2*raw.apl,raw.utility,atol=1e-10)
    assert (raw.rescued<=raw.excluded).all()
    assert (raw.query("method=='gps256'").excluded==0).all()
    for key,g in raw.groupby('method'):
        fixed=key.startswith('gps') or key in ('mean','winner')
        expected=[0] if fixed else [7,42,218]
        assert sorted(g.seed.unique())==expected
        assert (g.groupby(['s','block']).size()==len(expected)).all()
    nblocks,nrows=(41,46720) if split=='train' else (11,14240)
    counts=raw[['s','block','n']].drop_duplicates()
    assert len(counts)==nblocks and counts.n.sum()==nrows
    assert set(counts.s)==set(range(36,40))
    by_block=raw.groupby(['s','block','method'])[METRICS].mean().unstack('method')
    assert not by_block.isna().any().any()
    rng=np.random.default_rng(218)
    expected=[]
    samples=[]
    for s,frame in by_block.groupby(level=0):
        w=counts.query('s==@s').sort_values('block').n.to_numpy()
        mat=frame.to_numpy()
        expected.append(w@mat/w.sum())
        j=rng.integers(w.size,size=(4000,w.size))
        freq=(j[:,:,None]==np.arange(len(w))).sum(1)*w
        samples.append(freq@mat/freq.sum(1,keepdims=True))
    points=pd.DataFrame(expected,index=range(36,40),columns=by_block.columns)
    summary=pd.read_csv(OUT/f'{split}_summary.csv',index_col=0)
    assert summary.index.is_unique and set(summary.index)==set(LABELS)
    scenario=pd.read_csv(OUT/f'{split}_scenario.csv')
    for key in METRICS:
        a=points[key][summary.index]
        np.testing.assert_allclose(summary[key],a.mean())
        np.testing.assert_allclose(a,scenario.pivot(index='s',columns='method',values=key)[summary.index])
    np.testing.assert_allclose(summary.utility_without36,points.utility.loc[37:,summary.index].mean())
    selected=min(summary.index,key=lambda k:(-points.utility[k].mean(),points.apl[k].mean(),k))
    if split=='train':
        choice=json.loads((OUT/'choice.json').read_text())
        assert choice['selected']==selected
        assert choice['coverage']==points.hit.mean().idxmax() and choice['loss']==points.apl.mean().idxmin()
        assert hashlib.sha256((OUT/'train_summary.csv').read_bytes()).hexdigest()==choice['sha256']
    bootstrap=pd.DataFrame(np.mean(samples,axis=0),columns=by_block.columns)
    intervals=pd.read_csv(OUT/f'{split}_intervals.csv')
    for metric in METRICS:
        center=points[metric].mean()
        dev=bootstrap[metric]-center
        radius=np.quantile(np.maximum.reduce([dev.sub(dev[ref],axis=0).abs().max(axis=1)
                                            for ref in ['gps64','full64']]),.95)
        for ref,d in intervals[intervals.metric==metric].groupby('ref'):
            d=d.set_index('method').loc[center.index]
            diff=center-center[ref]
            np.testing.assert_allclose(d.delta,diff,atol=1e-10)
            res=bootstrap[metric].sub(bootstrap[metric][ref],axis=0)
            np.testing.assert_allclose(d[['low','high']],np.percentile(res,[2.5,97.5],axis=0).T,atol=1e-10)
            if ref in ('gps64','full64'):
                np.testing.assert_allclose(d.simultaneous_low,diff-radius,atol=1e-10)
                np.testing.assert_allclose(d.simultaneous_high,diff+radius,atol=1e-10)
    return summary,selected


def table():
    train,chosen=replay('train')
    val,_=replay('val')
    t=pd.read_csv(OUT/'latency.csv')
    assert len(t)==76 and (t.n==50).all() and (t.p95_ms>=t.median_ms).all()
    assert set(t.method)==set(val.index) and (t.groupby('method').s.nunique()==4).all()
    lines=[]
    for name,label in LABELS.items():
        x=val.loc[name]
        times=t[t.method==name]
        if name==chosen:
            label=r'\textbf{'+label+'}'
        lines.append(f'{label} & {train.loc[name,"utility"]:.2f} & {x.hit:.2f} & {x.apl:.3f} & '
                     f'{x.severe:.2f} & {x.utility:.2f} & {x.utility_without36:.2f} & '
                     f'{times.median_ms.min():.2f}--{times.median_ms.max():.2f} & {times.p95_ms.max():.2f} '+r'\\')
    return '\n'.join(lines)+'\n'


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    chosen=json.loads((OUT/'choice.json').read_text())['selected']
    rows=pd.read_csv(OUT/'val_scenario.csv')
    fig,axes=plt.subplots(2,1,figsize=(3.45,2.85),sharex=True)
    names=list(dict.fromkeys([chosen,'gps64','selective','forest_power']))
    for name,color,marker in zip(names,['#036958','#bf5019','#314c82','#673674'],['o','s','^','D']):
        group=rows[rows.method==name].sort_values('s')
        for ax,key in zip(axes,['hit','apl']):
            ax.plot(group.s,group[key],color=color,marker=marker,ms=4,lw=.9,label=LABELS[name])
    for ax,label in zip(axes,['Within 3 dB (%)','Mean loss (dB)']):
        ax.set_xticks([36,37,38,39])
        ax.spines[['right','top']].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y',color='#e1e4e6',lw=.5)
        ax.tick_params(labelsize=7)
        ax.set_ylabel(label,fontsize=7)
    axes[-1].set_xlabel('Scenario',fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,fontsize=7,frameon=False)
    fig.subplots_adjust(left=.17,right=.97,top=.80,bottom=.16,hspace=.19)
    fig.savefig(HERE/'sensitivity.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    (HERE/'selection.tex').write_text(table(),encoding='utf8')
    plot()
    print((OUT/'choice.json').read_text())
