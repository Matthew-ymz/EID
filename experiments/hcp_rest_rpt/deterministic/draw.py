"""Show the full target tree with Yeo-7 voxel shares, using post-hoc labels only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
from compare import OUT, HERE, N, get_tree, reference, branch_info
import numpy as np

ink,muted,accent='#233a52','#52697c','#00796f'
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,
    'axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3,'savefig.facecolor':'white',
    'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#8193a1'})
voxels,rois,colors,names=reference()
frac=voxels/voxels.sum(1)[:,None]
labels=['Visual','Somatomotor','Dorsal attention','Salience / ventral attention','Limbic','Control','Default']
def layout(nodes):
    order=[]
    def visit(k):
        if len(k)==1:
            order.append(k[0]-1)
            return len(order)-1,1
        node=nodes[tuple(k)]
        pts=[visit(c) for c in sorted(node['children'],key=lambda c:(len(c),c))]
        x=(pts[0][0]+pts[-1][0])/2
        node.update(x=x,pts=pts)
        return x,len(k)
    visit(list(range(1,N+1)))
    assert sorted(order)==list(range(N))
    return order

def draw_panel(fig,folder,origin,height,caption,detail):
    nodes=get_tree(folder)
    order=layout(nodes)
    summary=branch_info(nodes)
    box=[.064,origin,.916,height]
    ax=fig.add_axes(box)
    ax.set_yscale('function',functions=(lambda x:np.sqrt(np.abs(x)),lambda y:y**2))
    ax.set(xlim=(-.65,N-.35),ylim=(1,103),xticks=[],yticks=[1,3,10,20,30,45,60,80,100] if detail else [1,5,15,30,50,75,100])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel('Regions in subtree  (square-root scale)' if detail else 'Regions in subtree',labelpad=10,fontsize=11)
    for j,node in nodes.items():
        if len(j)==1:continue
        pts=node['pts']; x=node['x']; y=len(j)
        multiple=sum(v>1 for _,v in pts)>=2
        ax.plot([pts[0][0],pts[-1][0]],[y,y],lw=1.15,color=ink,solid_capstyle='round')
        for u,v in pts:
            ax.plot([u,u],[v,y],lw=.8 if v==1 else 1.15,color='#8097a6' if v==1 else ink,zorder=1)
        ax.scatter([x],[y],marker='D' if multiple else 'o',s=36 if multiple else 16,
                   c=accent if multiple else ink,zorder=4,edgecolors='white',linewidths=.45)
        if multiple:
            ax.annotate(str(y), (x,y), xytext=(5,4), textcoords='offset points',
                        color=accent,fontsize=10 if detail else 9,weight='bold')
    ax.scatter(np.arange(N),np.ones(N),c=ink,s=6,clip_on=False)
    ax.text(0,1.04,caption,transform=ax.transAxes,weight='bold',fontsize=14 if detail else 12,ha='left')
    txt='528 participants     •     100 cortical regions     •     0.72 s lag' if detail else (
        f"{summary['internal']} splits     •     {summary['multi']} multiway     •     {summary['two_or_more_groups']} with ≥2 non-singleton groups")
    ax.text(1,1.04,txt,transform=ax.transAxes,fontsize=10.5,ha='right',color=muted)
    if detail:
        ax.text(.99,.93,'Number of child groups with at least two regions',weight='bold',
                transform=ax.transAxes,ha='right',va='top',fontsize=11)
        n=summary['two_or_more_groups']
        ax.legend(handles=[Line2D([],[],color=ink,marker='o',ls='',label=f"Zero or one  ({summary['internal']-n})"),
                           Line2D([],[],color=accent,marker='D',ls='',label=f"Two or more  ({n})")],
                  loc='upper right',bbox_to_anchor=(.997,.89),ncol=2,columnspacing=1,
                  handletextpad=.3,frameon=False)
    stripe=.05 if detail else .033
    bar=fig.add_axes([box[0],origin-stripe-.012,box[2],stripe])
    bar.set(xlim=ax.get_xlim(),ylim=(0,1));bar.axis('off')
    bottom=np.zeros(N)
    for i,col in enumerate(colors):
        bar.bar(np.arange(N),frac[order,i],bottom=bottom,width=.93,color=col,lw=0)
        bottom+=frac[order,i]
    bar.text(-1.6,.5,'Yeo 7',fontsize=9,va='center',ha='right')
    if detail:
        for pos,k in enumerate(order):
            bar.text(pos,-.39,rois[k]['hemisphere'],size=7.5,ha='center',va='center',color=muted)
            bar.text(pos,-.78,str(k+1),rotation=90,size=7.8,ha='center',va='top')
        bar.text(-1.6,-1.08,'ROI',fontsize=9,va='center',ha='right')
        for leaves in [(4,25),(20,92),(30,53),(34,44),(76,88)]:
            assert leaves in nodes
            locs=[order.index(i-1) for i in leaves]
            lo,hi=min(locs)-.29,max(locs)+.29
            c=ink if leaves in [(4,25),(20,92)] else accent
            bar.plot([lo,lo,hi,hi],[-1.5,-1.72,-1.72,-1.5],lw=1,clip_on=False,color=c)
        bar.text(-.2,-1.63,'Brackets mark the two visual pairs (navy) and the three pairs retained from the previous tree (teal).',
                 fontsize=9,va='center',color=muted,ha='left')
    return order

def finish(f,name):
    f.legend(handles=[Patch(color=col,label=l) for l,col in zip(labels,colors)],ncol=7,
             loc='lower center',bbox_to_anchor=(.515,.01),fontsize=10,handlelength=1.,
             borderaxespad=.5,handletextpad=.5,columnspacing=2.15,frameon=False)
    f.savefig(OUT/(name+'.png'),dpi=240)
    if name=='rpt':f.savefig(OUT/'rpt.pdf')
    plt.close(f)

if __name__=='__main__':
    f=plt.figure(figsize=(14,7))
    draw_panel(f,OUT,.25,.665,'Multiway RPT    /    HCP REST1_LR    /    No residual noise',True)
    finish(f,'rpt')
    f=plt.figure(figsize=(13,9))
    draw_panel(f,HERE,.61,.33,'a    Independent residual noise',False)
    draw_panel(f,OUT,.146,.33,'b    No residual noise',False)
    finish(f,'comparison')
