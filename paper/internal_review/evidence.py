"""Recompute the fixed-pool ceiling and figures from tracked aggregates only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]/'results'


def bounds():
    d = pd.read_csv(RESULTS/'locked_eval_v1/test_scenarios.csv')
    gps = d.loc[d.method=='gps_shift9'].set_index('scenario')
    f = d.loc[d.method=='f14_power_aware_f11'].copy()
    assert len(gps)==4 and len(f)==12 and set(f.seed)=={7,42,218}
    assert not f.duplicated(['scenario','seed']).any()
    hits = gps.n_windows*gps.hit_3db/100
    np.testing.assert_allclose(hits,hits.round(),rtol=0,atol=1e-7)
    for row in f.itertuples():
        s = row.scenario
        assert row.n_windows==gps.n_windows[s] and row.excluded==gps.excluded[s]
        assert abs(row.hit_3db*row.n_windows/100-hits[s]-row.gains+row.losses)<1e-6
    a = gps[['n_windows','excluded']].copy()
    a['gps_hits'] = hits.round().astype(int)
    a['ceiling_hits'] = a.n_windows-a.excluded
    a['max_extra'] = a.ceiling_hits-a.gps_hits
    for sd,g in f.groupby('seed'):
        a[f'f14_hits_{sd}'] = a.gps_hits+(g.gains-g.losses).set_axis(g.scenario)
    a['ceiling_pct'] = 100*a.ceiling_hits/a.n_windows
    a['f14_pct'] = f.groupby('scenario').hit_3db.mean()
    a['difference_pp'] = a.f14_pct-a.ceiling_pct
    return a


def figures(a):
    plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False})
    fig,ax = plt.subplots(figsize=(3.42,2.52))
    x = a.difference_pp[::-1]
    ax.barh(range(4),x,height=.47,color=['#096e78' if v>0 else '#aa4916' for v in x])
    ci = pd.read_csv(RESULTS/'review_v2/replay_intervals.csv').query("split=='test'").set_index('stat')
    lo,mid,hi = ci.loc[['low','mean','high'],'vs_ceiling']
    np.testing.assert_allclose(mid,x.mean(),atol=1e-6)
    ax.axhline(-.5,color='#d3d9dd',lw=.7)
    ax.plot([lo,hi],[-1,-1],lw=2,color='#243854')
    ax.plot(mid,-1,'o',color='#243854',ms=4)
    ax.text(hi+.11,-1,f'{mid:+.2f}',va='center',color='#243854')
    ax.set_yticks(range(-1,4),['Mean']+[f'S{s}' for s in x.index])
    ax.set_xlim(-4.6,3.6)
    ax.axvline(0,color='#273b42',lw=.8)
    ax.set_xlabel('F14 minus fixed-pool ceiling (points)')
    ax.tick_params(length=0,pad=4)
    for i,v in enumerate(x):
        ax.text(v+np.sign(v)*.11,i,f'{v:+.2f}',va='center',ha='left' if v>0 else 'right')
    fig.tight_layout(pad=.55)
    fig.savefig(HERE/'ceiling.pdf')
    plt.close(fig)
    d = pd.read_csv(RESULTS/'dhaka_v2/summary.csv')
    d = d[(d.method=='robust')&(d.reference=='f14')].set_index('case')
    labels = dict(reference='Reference',gps2m='GPS 2 m',blockage='Blockage',yaw='Yaw +7°',
                  combined='Combined',reversed='Reversed')
    fig,axs = plt.subplots(1,2,figsize=(6.85,2.35),sharey=True)
    for ax,key,title in zip(axs,['apl','hit'],['Loss change (dB) · lower is better','Coverage change (points) · higher is better']):
        for i,k in enumerate(reversed(labels)):
            r = d.loc[k]
            lo,hi,v = [r[key+s] for s in ['_lo','_hi','_delta']]
            color = '#677885' if lo<=0<=hi else ('#096e78' if (v<0)==(key=='apl') else '#aa4916')
            ax.plot([lo,hi],[i,i],lw=2,color=color)
            ax.plot(v,i,'o',ms=5,color=color)
        ax.axvline(0,color='0.4',lw=.7,zorder=0)
        ax.set_yticks(range(len(labels)),list(labels.values())[::-1])
        ax.set_title(title,loc='left',fontsize=9,fontweight='bold')
        ax.set_ylim(-.6,len(labels)-.4)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',alpha=.25)
    fig.tight_layout(pad=.7)
    fig.savefig(HERE/'stress.pdf')
    plt.close(fig)


if __name__=='__main__':
    a = bounds()
    a.to_csv(HERE/'ceiling.csv',float_format='%.8f')
    figures(a)
    print(a.to_string())
