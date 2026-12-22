"""Exact size profiles of raw and relative binary cuts at one parent."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

here=Path(__file__).resolve().parent
rows=json.loads((here/'audit.json').read_text())['small']['17']
ind=np.arange(1,11)
toy=ind*((10-ind)*5.+10.)
rho=.2
hom=.5*np.log2(1+rho**2*ind*(20-ind)/((1-rho)*(1+19*rho)))
hcp=np.array([r['min_f']['f'] for r in rows])
profs=[
    (toy,toy/(55*ind),toy/(55*ind*(20-ind)/19)),
    (hom,hom/(ind*hom[0]),np.ones_like(hom)),
    (hcp,np.array([r['min_phi']['phi'] for r in rows]),hcp/np.array([r['mean_bits'] for r in rows]))
]
assert all(np.isfinite(s).all() and (s>0).all() for group in profs for s in group)
print('minima by size, HCP', [tuple([s.argmin()+1,s.min()]) for s in profs[-1]])
print('equicorrelated',hom[0],hom[-1],profs[1][1][-1])
ink='#233a52'; teal='#00796f'; rust='#b34925'
plt.rcParams.update({'font.family':'Arial','font.size':10,'text.color':ink,'axes.labelcolor':ink,
    'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#78909e','axes.linewidth':.75,'axes.titlecolor':ink,
    'axes.titleweight':'bold','axes.titlesize':12})
fig,axs=plt.subplots(2,3,figsize=(12,5.6))
fig.subplots_adjust(left=.077,bottom=.22,top=.885,right=.98,wspace=.25,hspace=.235)
for c,(raw,vol,rel) in enumerate(profs):
    x=np.arange(1,len(raw)+1)
    for i,ax in enumerate(axs[:,c]):
        ax.set(xlim=(.55,x[-1]+.45),xticks=x)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e5eaee',lw=.6)
        if not i:
            ax.set_title(['a    Two planted groups of 10','b    No groups, equal correlations','c    HCP, 17-region subtree'][c],loc='left',pad=14)
            ax.tick_params(labelbottom=False)
        else:
            ax.set(ylim=(0,1.105),yticks=[0,.25,.5,.75,1])
    for ax,y,color,symbol,ls in [(axs[0,c],raw,ink,'o','-'),(axs[1,c],vol,teal,'o','-'),(axs[1,c],rel,rust,'s','--')]:
        ax.plot(x,y,ls,lw=1.5,color=color,marker=symbol,ms=4.5,markeredgecolor=color,markerfacecolor='white')
        if np.ptp(y)>1e-8:
            j=y.argmin()
            ax.scatter(x[j],y[j],s=51,c=color,marker=symbol,zorder=4,edgecolor='white',lw=.6)
    axs[0,c].set_ylim(0,raw.max()*1.14)
    axs[0,c].annotate(['55 bits','%.3f bits'%hom[0],'0.115 bits'][c],(1,raw[0]),xytext=(9,-7),textcoords='offset points',va='top',fontsize=9,weight='bold')
axs[0,0].set_ylabel('Minimum cut (bits)')
axs[1,0].set_ylabel('Minimum relative score')
axs[1,1].set_xlabel('Number of regions or variables on the smaller side',labelpad=9)
fig.legend(handles=[Line2D([],[],color=teal,marker='o',markerfacecolor='white',label='Divide by smaller singleton volume'),
    Line2D([],[],color=rust,ls='--',marker='s',markerfacecolor='white',label='Divide by mean cost at the same size'),
    Line2D([],[],color=ink,marker='o',lw=0,label='Unique minimum across sizes')],
    loc='lower center',bbox_to_anchor=(.52,.018),frameon=False,ncol=3,columnspacing=3)
fig.savefig(here/'cuts.png',dpi=220)
