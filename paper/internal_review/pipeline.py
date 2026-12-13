"""Draw the forecast and audit boundaries without releasing GPS coordinates."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,ax = plt.subplots(figsize=(7.05,1.8))
ax.set(xlim=(0,10),ylim=(0,3))
ax.axis('off')
navy,teal,brown = '#1c384e','#036c69','#914114'
for i,(title,a,b) in enumerate([
 ('Released GPS','Two vehicles','5 or 9 samples'),
 ('Geometry','256 directions','64 candidates'),
 ('Trajectory','28 options','5 initial beams'),
 ('Exchange','Risk gate','0, 1 or 2 swaps'),
 ('Decision','5 distinct beams','Fixed before sweep')]):
    x = .04+2*i
    color = teal if i in (3,4) else navy
    ax.add_patch(FancyBboxPatch((x,1.15),1.76,1.37,boxstyle='round,pad=0.04,rounding_size=.08',facecolor='#f1f6f7',edgecolor=color,lw=.8))
    for j,label in enumerate((title,a,b)):
        ax.text(x+.88,2.23-.39*j,label,ha='center',va='center',color=color,fontsize=7.5 if j else 8,weight='normal' if j else 'bold')
    if i<4:
        ax.annotate('',xy=(x+1.98,1.84),xytext=(x+1.79,1.84),arrowprops=dict(arrowstyle='->',color=navy,shrinkA=0,shrinkB=0,lw=1))
ax.text(.02,2.78,'Forecast from recorded histories',weight='bold',color=navy)
ax.plot([0,9.9],[.94,.94],color=brown,lw=.6,ls='--')
ax.text(.02,.61,'Offline scoring only',weight='bold',color=brown)
ax.text(.02,.19,'Four receive panels × 64 powers at the target row',color=brown)
ax.text(5.25,.61,'Best of five versus best of 256',weight='bold',color=brown)
ax.text(5.25,.19,'Coverage within 3 dB and mean deficit',color=brown)
ax.annotate('',xy=(9.08,.49),xytext=(9.08,1.14),arrowprops=dict(arrowstyle='->',color=brown))
fig.subplots_adjust(left=.015,right=.99,bottom=.03,top=.99)
fig.savefig(Path(__file__).with_name('pipeline.pdf'))
