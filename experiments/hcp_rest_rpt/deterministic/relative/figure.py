"""Label-blind tree ordering and post-hoc Yeo-7 reference stripes."""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from draw import (plt, np, Patch, Line2D, NullLocator, layout, frac, labels, colors,
                  rois, ink, muted, accent, N, get_tree, branch_info)


def panel(fig, folder, bottom, height, caption, detail, *, highlight=False):
    nodes=get_tree(folder)
    order=layout(nodes)
    stat=branch_info(nodes)
    ax=fig.add_axes([.061,bottom,.918,height])
    ax.set_yscale('function',functions=(lambda x:np.sqrt(abs(x)), lambda y:y**2))
    ax.set(xlim=(-.7,N-.3),ylim=(1,108),xticks=[],yticks=[1,3,10,20,30,45,60,80,100] if detail else [1,5,15,30,50,75,100])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel('Regions in subtree  (square-root scale)' if detail else 'Regions in subtree',labelpad=11,fontsize=11)
    quartet=(4,20,25,92)
    if highlight:
        assert quartet in nodes
        positions=[order.index(i-1) for i in quartet]
        assert max(positions)-min(positions)==3
        ax.axvspan(min(positions)-.48,max(positions)+.48,0,.27,color=colors[0],alpha=.105,lw=0)
    for key,row in nodes.items():
        y=len(key)
        if y==1:continue
        x,pts=row['x'],row['pts']
        fork=sum(v>1 for _,v in pts)>=2
        ax.plot([pts[0][0],pts[-1][0]],[y,y],color=ink,lw=1.18,solid_capstyle='round')
        for u,v in pts:
            ax.plot([u,u],[v,y],lw=.84 if v==1 else 1.22,color='#8a9faf' if v==1 else ink,zorder=1)
        ax.scatter(x,y,s=41 if fork else 17,marker='D' if fork else 'o',color=accent if fork else ink,
                   edgecolors='white',linewidths=.45,zorder=4)
        if fork and (detail or y>=10) and (not highlight or y<99):
            ax.annotate(str(y), (x,y),xytext=(6,4),textcoords='offset points',
                        color=accent,fontsize=10 if detail else 9,weight='bold')
    ax.scatter(np.arange(N),np.ones(N),c=ink,s=6.5,clip_on=False)
    ax.text(0,1.055,caption,transform=ax.transAxes,ha='left',weight='bold',fontsize=14 if detail else 12)
    sub='HCP REST1_LR     /     528 participants     /     0.72 s lag' if detail else (
        f"{stat['internal']} splits     •     {stat['multi']} multiway     •     {stat['two_or_more_groups']} with ≥2 non-singleton groups")
    ax.text(1,1.055,sub,transform=ax.transAxes,ha='right',fontsize=10.5,color=muted)
    h=.049 if detail else .033
    bar=fig.add_axes([.061,bottom-h-.012,.918,h])
    bar.set(xlim=ax.get_xlim(),ylim=(0,1));bar.axis('off')
    low=np.zeros(N)
    for i,col in enumerate(colors):
        bar.bar(np.arange(N),frac[order,i],bottom=low,width=.94,color=col,lw=0)
        low+=frac[order,i]
    bar.text(-1.6,.5,'Yeo 7',fontsize=9,va='center',ha='right')
    if detail:
        for pos,k in enumerate(order):
            bar.text(pos,-.39,rois[k]['hemisphere'],size=7.5,ha='center',va='center',color=muted)
            bar.text(pos,-.78,str(k+1),rotation=90,size=7.8,ha='center',va='top')
        bar.text(-1.6,-1.06,'ROI',fontsize=9,va='center',ha='right')
        def bracket(g,label,dy=0):
            xs=[order.index(k-1) for k in g]
            lo,hi=min(xs)-.35,max(xs)+.35
            assert max(xs)-min(xs)+1==len(xs)
            bar.plot([lo,lo,hi,hi],np.array([-1.52,-1.74,-1.74,-1.52])+dy,lw=.9,color=muted,clip_on=False)
            bar.text((lo+hi)/2,-1.89+dy,label,ha='center',va='top',size=9,color=ink,clip_on=False)
        if highlight:
            bracket(quartet, 'Visual (Yeo 7)')
            bar.text(-.2,-1.78,'Shading marks regions 4, 20, 25 and 92.',ha='left',va='center',fontsize=9,color=muted)
        else:
            top=next(v for j,v in nodes.items() if len(j)==97)
            single=[c[0] for c in top['children'] if len(c)==1]
            bracket(single,f'{len(single)} single regions from the same split')
            for c in top['children']:
                if len(c)>=5: bracket(c, f'{len(c)} regions')
        fig.legend(handles=[Line2D([],[],ls='',marker='D',color=accent,label='At least two child groups of size ≥2'),
                            Line2D([],[],ls='',marker='o',color=ink,label='All other splits')],
                   ncol=2,loc='lower center',bbox_to_anchor=(.515,.051),frameon=False,
                   fontsize=10,handletextpad=.3,columnspacing=2.2)
    elif highlight:
        lo,hi=min(positions)-.37,max(positions)+.37
        bar.plot([lo,lo,hi,hi],[-.15,-.37,-.37,-.15],color=colors[0],lw=.9,clip_on=False)
        bar.text((lo+hi)/2,-.54,'4, 20, 25, 92',ha='center',va='top',color=colors[0],fontsize=9,clip_on=False)
    return order


def finish(f,name, *, output=ROOT, pdf=False):
    f.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],ncol=7,
             loc='lower center',bbox_to_anchor=(.515,.007),fontsize=10,handlelength=1.,
             borderaxespad=.5,handletextpad=.5,columnspacing=2.15,frameon=False)
    f.savefig(output/(name+'.png'),dpi=240)
    if name=='rpt' or pdf:f.savefig(output/(name+'.pdf'))
    plt.close(f)

if __name__=='__main__':
    fig=plt.figure(figsize=(14,7.6))
    panel(fig,ROOT,.30,.60,'Multiway RPT    /    Same-size normalization',True)
    finish(fig,'rpt')
    fig=plt.figure(figsize=(13,9.5))
    panel(fig,ROOT.parent,.61,.32,'a    Original minimum cut',False)
    panel(fig,ROOT,.15,.32,'b    Same-size normalization',False)
    finish(fig,'comparison')
