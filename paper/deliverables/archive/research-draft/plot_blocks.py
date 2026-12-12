import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
df=pd.read_csv(Path(__file__).with_name('block_evidence.csv'))
fig,axs=plt.subplots(1,2,figsize=(6.85,2.85),sharey=True,gridspec_kw={'wspace':.12})
for ax,title,key,scale,xlim in zip(axs,['Reduction in mean loss (dB)','Change in coverage (percentage points)'],['delta_apl_vs_gps','delta_3db_vs_gps'],[-1,1],[(-.4,4.25),(-2,19.6)]):
 ax.set(xlim=xlim,ylim=(12.65,-.7))
 ax.set_title(title,loc='left',fontsize=9,fontweight='bold',pad=6)
 for i,j in [(3,5),(10,12)]: ax.axhspan(i-.5,j+.5,color='#f0f4f6',zorder=0)
 ax.axvline(0,color='#4d555a',lw=.65)
 for i,r in df.iterrows():
  x=round(scale*r[key],4)
  col='#ad4219' if x<0 else '#096e78' if x else '#657079'
  ax.plot([0,x],[i,i],lw=2.8,color=col,solid_capstyle='round')
  ax.plot(x,i,'o',color=col,markersize=3.8)
  ax.annotate(f'{x:.2f}' if x else '0',(max(x,0),i),xytext=(5,0),textcoords='offset points',va='center',fontsize=7,color=col)
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,labelsize=7)
 ax.grid(axis='x',lw=.35,color='#cdd5da')
 ax.set_axisbelow(True)
axs[0].set_yticks(range(13),[f"S{int(r.scenario)}   B{int(r.block)}" for _,r in df.iterrows()])
fig.subplots_adjust(left=.115,right=.99,top=.90,bottom=.085)
fig.savefig(Path(__file__).with_name('blocks.pdf'))
