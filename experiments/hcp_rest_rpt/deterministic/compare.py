"""Only after building both trees, quantify topology and descriptive atlas overlap."""
from pathlib import Path
import sys
import json
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from rest import N, ASSET, HERE

def get_tree(folder):
    tree=json.loads((folder/'tree.json').read_text())['tree']
    return {tuple(sorted(n['leaves'])):n for n in tree}

def reference():
    a=np.load(ASSET)
    rois=json.loads((HERE/'regions.json').read_text())
    voxels=np.zeros((N,7))
    for i,reg in enumerate(rois):
        ix=np.asarray(reg['parcels'])-1
        assert reg['roi']==i+1
        np.add.at(voxels[i],a['yeo7'][ix],a['voxel_counts'][ix])
    return voxels,rois,a['colors7'],a['families7']

def branch_info(nodes):
    branch=[k for k in nodes if len(k)>1]
    forks=[k for k in branch if sum(len(c)>1 for c in nodes[k]['children'])>=2]
    main=[]
    k=tuple(range(1,N+1))
    while len(k)>1:
        kids=sorted(nodes[k]['children'],key=lambda x:(len(x),x),reverse=True)
        main.append([len(k),[len(c) for c in kids]])
        if len(kids[1])>1: break
        k=tuple(kids[0])
    return dict(internal=len(branch),multi=sum(len(nodes[k]['children'])>2 for k in branch),
        two_or_more_groups=len(forks),fork_sizes=sorted(map(len,forks),reverse=True),
        initial_splits=main, max_arity=max(len(nodes[k]['children']) for k in branch))

def compare():
    old=get_tree(HERE); new=get_tree(OUT)
    voxels,rois,colors,names=reference()
    dominant=voxels.argmax(1)
    def inner(tree):return {k for k in tree if 1<len(k)<N}
    shared=inner(old)&inner(new)
    exact=sum(sorted(new[k]['children'])==sorted(old[k]['children']) for k in shared)
    report=dict(old=branch_info(old),new=branch_info(new),shared_proper_groups=len(shared),
                same_direct_children=exact,common_members=sorted(shared,key=lambda x:(len(x),x)))
    def profile(k):
        v=voxels[np.asarray(k)-1].sum(0)
        return {str(n):round(float(x/v.sum()),5) for n,x in zip(names,v) if x}
    report['examples']=[]
    for k in sorted(inner(old),key=lambda k:(len(k),k)):
        if len(k) in (3,15):
            best=max(inner(new),key=lambda x:len(set(k)&set(x))/len(set(k)|set(x)))
            report['examples'].append(dict(group=k,atlas=profile(k),recovered=k in new,
                     smallest_superset=min((j for j in new if set(k)<=set(j)),key=len),
                     best_overlap=best))
    for c,name in enumerate(names):
        reg=set(np.where(dominant==c)[0]+1)
        out={}
        for m,tree in [('old',old),('new',new)]:
            def jac(x):return len(reg&set(x))/len(reg|set(x))
            best=min(inner(tree),key=lambda k:(-jac(k),len(k),k))
            out[m]=dict(group=best,n=len(best),hits=len(set(best)&reg),
                        total=len(reg),jaccard=jac(best),fractions=profile(best))
        report[str(name)]=out
    (OUT/'comparison.json').write_text(json.dumps(report,indent=1)+'\n')
    for t in ['old','new']:
        print(t,report[t])
    print('identical',len(shared),'children',exact)
    for item in report['examples']:
        print(item['group'],item['recovered'],'smallest superset',len(item['smallest_superset']),'best n',len(item['best_overlap']))
    for name in names:
        print(name,[(v['n'],v['hits'],v['total'],round(v['jaccard'],3)) for v in report[str(name)].values()])

if __name__=='__main__':
    compare()
