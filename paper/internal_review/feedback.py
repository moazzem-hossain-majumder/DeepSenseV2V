"""Generate the feedback study tables and link-budget figure from public evidence."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'results/feedback_v8'
NAMES={'fixed':'Fixed','instant':'Instant lookup','held':'Held lookup','conditional':'Conditional lookup',
       'menu_raw':'Original menu','menu_held':'Held menu','menu_conditional':'Conditional menu',
       'exchange':'Exchange 64','joint':'Joint neural','rf_exchange':'RF + exchange'}
for k in ('raw','held','conditional'):
    NAMES['nearest_'+k]='Nearest '+k
for lag in [1,5,24]:
    for key,name in [('cold','Local'),('warm','Full start'),('particle','Particle'),
                     ('fixed_mix','Fixed hybrid'),('hybrid','Adaptive hybrid')]:
        NAMES[key+str(lag)]=f'{name} L{lag}'


def tables():
    test=pd.read_csv(OUT/'test_summary.csv',index_col=[0,1])
    train=pd.read_csv(OUT/'train_summary.csv',index_col=[0,1])
    cost=pd.read_csv(OUT/'link.csv').groupby('method').probes.mean()
    main,extra=[],[]
    assert set(test.loc['all'].index)==set(NAMES)
    for k,label in NAMES.items():
        a=test.loc['all',k]
        if k=='menu_conditional':
            label=r'\textbf{'+label+'}'
        if k in ('menu_raw','menu_held','menu_conditional','exchange','held','joint','cold24',
                 'particle24','hybrid24','rf_exchange','fixed_mix1','fixed_mix5','fixed_mix24','warm24'):
            main.append(f'{label} & {cost[k]:.1f} & {a.hit:.2f} & {a.loss:.3f} & {a.severe:.2f} & '
                        f'{test.loc[("slow",k),"hit"]:.2f} & {test.loc[("mid",k),"hit"]:.2f} & '
                        f'{test.loc[("moving",k),"hit"]:.2f} & {test.loc[("crossing",k),"hit"]:.2f} '+r'\\')
        extra.append(f'{label} & {train.loc[("all",k),"score"]:.2f} & {a.score:.2f} & {a.hit:.2f} & '
                     f'{a.loss:.3f} & {a.severe:.2f} & {cost[k]:.2f} '+r'\\')
    return ['\n'.join(lines)+'\n' for lines in (main,extra)]


def plot():
    import matplotlib.pyplot as plt
    df=pd.read_csv(OUT/'link.csv').groupby(['method','snr'])[['eta','outage']].mean()
    fig,ax=plt.subplots(1,2,figsize=(6.85,2.7))
    names=['menu_raw','menu_conditional','exchange','cold24','hybrid24','fixed_mix1']
    for k,c,m in zip(names,['#888888','#00635b','#7b4083','#a34417','#254891','#111111'],'os^DvX'):
        for panel,key in zip(ax,['eta','outage']):
            z=df.loc[k]
            panel.plot(z.index,z[key],marker=m,ms=4,lw=1.1,color=c,label=NAMES[k])
    for panel,label in zip(ax,['Net rate proxy (bit/s/Hz)','Modeled outage (%)']):
        panel.set_ylabel(label,size=8)
        panel.set_xlabel('Assumed best-beam SNR (dB)',size=8)
        panel.set_xticks([5,10,15,20,25])
        panel.spines[['top','right']].set_visible(False)
        panel.grid(axis='y',color='.9')
        panel.tick_params(labelsize=7)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,fontsize=7,frameon=False)
    fig.tight_layout(rect=[0,0,1,.84])
    fig.savefig(HERE/'feedback.pdf',metadata={'CreationDate':None})


if __name__=='__main__':
    for name,body in zip(['rows8','all8'],tables()):
        (HERE/f'{name}.tex').write_text(body)
    plot()
