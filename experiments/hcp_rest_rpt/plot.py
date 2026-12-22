"""Tree, reference annotations, and held-out diagnostics. Only this file uses anatomical labels."""
from rest import ASSET, HERE, N, corr, np, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3,
    'savefig.facecolor':'white','axes.labelcolor':'#243649','text.color':'#243649',
    'xtick.color':'#35485b','ytick.color':'#35485b','axes.edgecolor':'#8193a1'})
z=np.load(HERE/'model.npz')
d=json.loads((HERE/'diagnosis.json').read_text())
p=json.loads((HERE/'pair.json').read_text())
out=json.loads((HERE/'tree.json').read_text())
nodes={tuple(j['leaves']):j for j in out['tree']}
groups=z['group']; a=np.load(ASSET)
ink='#233a52'; muted='#52697c'; red='#bf482b'; teal='#087e80'
def reference():
    w=a['voxel_counts']; networks=a['yeo7']
    counts=np.zeros((N,7))
    np.add.at(counts,(groups,networks),w)
    frac=counts/counts.sum(1)[:,None]
    ids=np.indices(a['volume7'].shape).reshape(3,-1)
    vs=a['volume7'].ravel()-1
    centers=(np.array([np.bincount(vs[vs>=0],x[vs>=0])/w for x in ids]).T@a['affine'][:3,:3].T)+a['affine'][:3,3]
    records=[]
    for i in range(N):
        sel=np.where(groups==i)[0]
        assert np.all(sel//500==sel[0]//500)
        records.append(dict(roi=i+1,hemisphere='LR'[sel[0]//500],centroid_mm=np.average(centers[sel],0,weights=w[sel]).round(2).tolist(),
            fractions={k:round(float(v),4) for k,v in zip(a['families7'],frac[i]) if v>0},
            parcels=(sel+1).tolist(),names=a['names7'][sel].tolist()))
    (HERE/'regions.json').write_text(json.dumps(records,indent=1)+'\n')
    return frac,records
frac,records=reference()
order=[]
def layout(k):
    n=nodes[tuple(k)]
    if len(k)==1:
        order.append(k[0]-1);return len(order)-1,1
    # Order siblings by size, then randomized ID. No label reordering.
    pts=[layout(i) for i in sorted(n['children'],key=lambda c:(len(c),c))]
    x=(pts[0][0]+pts[-1][0])/2
    n.update(x=x,pts=pts)
    return x,len(k)
layout(range(1,N+1))
assert sorted(order)==list(range(100))
def save(f,name):
    f.savefig(HERE/(name+'.png'),dpi=240)
    if name=='rpt': f.savefig(HERE/'rpt.pdf')
    plt.close(f)

def tree():
    f=plt.figure(figsize=(14,7.0))
    ax=f.add_axes([.063,.27,.918,.64])
    ax.set_yscale('function',functions=(lambda x:np.sqrt(np.abs(x)),lambda y:y**2))
    ax.set(xlim=(-.7,99.7),ylim=(1,102),xticks=[],yticks=[1,3,10,19,31,45,63,78,100])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel('Regions in a subtree  (square-root scale)',labelpad=11,fontsize=11)
    ax.spines['bottom'].set_visible(False)
    for n in nodes.values():
        y=len(n['leaves'])
        if y==1:continue
        x=n['x']; pts=n['pts']
        ax.plot([pts[0][0],pts[-1][0]],[y,y],lw=1.15,color=ink,solid_capstyle='round')
        for u,v in pts:
            ax.plot([u,u],[v,y],lw=.8 if v==1 else 1.15,color='#8097a6' if v==1 else ink,zorder=1)
        neg=n['full_noise_psi'] < -1e-10
        ax.scatter([x],[y],marker='D' if neg else 'o',s=27 if neg else 18,c=red if neg else ink,zorder=4,edgecolors='white',linewidths=.45)
    ax.text(0,1.055,'Multiway RPT    /    HCP REST1_LR',transform=ax.transAxes,weight='bold',fontsize=14,ha='left')
    ax.text(1,1.055,'528 participants     •     100 cortical regions     •     0.72 s lag',transform=ax.transAxes,fontsize=11,ha='right',color=muted)
    ax.text(.98,.948,'Fixed splits rescored with correlated errors',ha='right',fontsize=11,weight='bold',transform=ax.transAxes)
    ax.legend(handles=[Line2D([],[],color=ink,marker='o',ls='',label='Positive  (27)'),Line2D([],[],color=red,marker='D',ls='',label='Negative  (17)')],
              loc='upper right',bbox_to_anchor=(.986,.94),ncol=2,columnspacing=1.15,handletextpad=.32,frameon=False)
    ax.scatter(np.arange(N),np.ones(N),c=ink,s=7,clip_on=False)
    ax2=f.add_axes([.063,.202,.918,.055])
    ax2.set(xlim=ax.get_xlim(),ylim=(0,1));ax2.axis('off')
    left=np.zeros(N);labels=['Visual','Somatomotor','Dorsal attention','Salience / ventral attention','Limbic','Control','Default']
    for c,col in enumerate(a['colors7']):
        ax2.bar(np.arange(N),frac[order,c],bottom=left,width=.93,color=col,lw=0)
        left+=frac[order,c]
    ax2.text(-1.5,.5,'Yeo 7',fontsize=9,va='center',ha='right')
    for pos,k in enumerate(order):
        ax2.text(pos,-.36,records[k]['hemisphere'],size=7.4,ha='center',va='center',clip_on=False,color=muted)
        ax2.text(pos,-.76,str(k+1),rotation=90,size=7.6,ha='center',va='top',clip_on=False,color=ink)
    ax2.text(-1.5,-1.06,'ROI',fontsize=9,va='center',ha='right')
    for leaves,txt in [([15,92,93],'3 regions'),(next(k for k in nodes if len(k)==15),'15 regions')]:
        xs=[order.index(i-1) for i in leaves]
        lo,hi=min(xs)-.38,max(xs)+.38
        assert int(round(hi-lo))==len(xs)
        ax2.plot([lo,lo,hi,hi],[-1.44,-1.6,-1.6,-1.44],color=ink,lw=.8,clip_on=False)
        ax2.text((lo+hi)/2,-1.72,txt,ha='center',va='top',fontsize=9,clip_on=False)
    f.legend(handles=[patch.Patch(color=col,label=l) for l,col in zip(labels,a['colors7'])],
       ncol=7,loc='lower center',bbox_to_anchor=(.515,.006),fontsize=10,handlelength=1.0,
       borderaxespad=.5,handletextpad=.5,columnspacing=2.15,frameon=False)
    save(f,'rpt')


def diagnostics():
    f=plt.figure(figsize=(12.6,5.15))
    ax=f.add_axes([.055,.218,.300,.648])
    cm=LinearSegmentedColormap.from_list('signed',[(0,ink),(.5,'#f8fafc'),(1.,red)])
    mat=corr(z['t'])[np.ix_(order,order)]
    np.fill_diagonal(mat,np.nan)
    hm=ax.imshow(mat,cmap=cm,vmin=-.7,vmax=.7,interpolation='nearest')
    ticks=[0,19,39,59,79,99]
    ax.set(xticks=ticks,yticks=ticks,xticklabels=np.add(ticks,1),yticklabels=np.add(ticks,1))
    ax.tick_params(labelsize=8)
    ax.set_xlabel('Position in tree',labelpad=4)
    ax.set_ylabel('Position in tree',labelpad=4)
    cb=f.colorbar(hm,cax=f.add_axes([.102,.069,.204,.02]),orientation='horizontal',ticks=[-.7,0,.7])
    cb.ax.tick_params(labelsize=8,pad=2)
    k,j=[order.index(i-1) for i in d['peak_train_pair_1based']]
    ax.scatter([k,j],[j,k],s=50,ec='black',fc='none',lw=1)
    f.text(.046,.948,'a   Held-out residual correlations',fontsize=12,weight='bold')
    b=f.add_axes([.427,.218,.222,.625])
    x=z['gains']
    b.hist(x,bins=np.arange(-12,157,4),color=ink,edgecolor='white',linewidth=.5)
    b.axvline(0,color=red,lw=1.2,ls='--')
    b.set(xlabel='Log score gain (bits / frame)',ylabel='Participants',xlim=(-13,158),xticks=[0,50,100,150])
    f.text(.394,.948,'b   Joint vs. independent errors',fontsize=12,weight='bold')
    b.text(.51,.93,f"{(x>0).sum()} / {len(x)}\nimproved" ,va='top',ha='left',fontsize=11,weight='bold',transform=b.transAxes)
    b.text(.51,.67,f"Median gain\n{np.median(x):+.2f} bits",va='top',ha='left',fontsize=10,transform=b.transAxes)
    c=f.add_axes([.726,.218,.248,.625])
    for i,(key,v) in enumerate(list(p.items())[:4]):
        x=i+.25*(i>=2);color=ink if i<2 else teal
        c.plot([x,x],[v['min'],v['max']],color=color,lw=1.1)
        c.plot([x,x],[v['q25'],v['q75']],color=color,lw=12,solid_capstyle='butt')
        c.scatter(x,v['median'],fc='white',ec=color,s=27,zorder=5)
        c.text(x,v['max']+.047,f"{v['median']:.3f}",ha='center',fontsize=9)
    c.axhline(0,color=muted,lw=.7,ls='--')
    c.set(xticks=[0,1,2.25,3.25],xticklabels=['1 lag','2 lags','1 lag','2 lags'],ylabel='Partial correlation',ylim=(-.1,1.05),xlim=(-.55,3.8))
    c.text(.5,-.165,'No GSR',transform=c.get_xaxis_transform(),ha='center',color=ink,weight='bold')
    c.text(2.75,-.165,'GSR',transform=c.get_xaxis_transform(),ha='center',color=teal,weight='bold')
    f.text(.693,.948,'c   Fixed pair    /    ROIs 49 & 83',fontsize=12,weight='bold')
    f.text(.85,.027,'Range, IQR and median across 526 people',fontsize=9,color=muted,ha='center')
    save(f,'residuals')
if __name__=='__main__':
    tree()
    diagnostics()
