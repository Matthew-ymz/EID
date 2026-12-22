"""Check conditional DTC directly, compare exact nodes, repeat denominator estimates."""
import sys
from run import (multistart, OUT, Audit, means, search, matrices, model_cut, denominator_seed,
                 random_orders, DRAWS, TOL, common_refinement, half, np, json, close_sets)
sys.path.insert(0,str(OUT.parent))
from compare import get_tree, reference, branch_info


def verify():
    V,K=matrices()
    old=get_tree(OUT.parent); new=get_tree(OUT)
    rows=json.loads((OUT/'search.json').read_text())
    report={}
    audit=Audit()
    exact_sample=json.loads((OUT.parent/'peeling'/'audit.json').read_text())['small']['17']
    best=min(exact_sample,key=lambda r:r['min_f']['f']/r['mean_bits'])
    group=next(g for g in old if len(g)==17)
    k,c=model_cut(K[0],group)
    mu=np.r_[0.,[r['mean_bits'] for r in exact_sample]]
    heuristic=search(k,c,mu,audit)
    answer=[group[i] for i in min(heuristic,key=heuristic.get)]
    assert answer==best['min_f']['leaves']
    assert abs(min(heuristic.values())-best['min_f']['f']/best['mean_bits'])<TOL
    report['prior_17_exact_vs_search']=dict(leaves=answer,ratio=min(heuristic.values()))
    # The old and new groups are different. Check feasibility and closure on the saved new tree.
    seen=set()
    errs=[]
    def outside(j):
        indices=sorted(set(range(1,101))-set(j))
        i=np.array(indices,dtype=int)-1
        return half(V[0][np.ix_(i,i)]) if len(i) else 0.
    h=half(V[0])
    def visit(g):
        assert g not in seen
        seen.add(g)
        children=new[g]['children']
        if not children:
            assert len(g)==1
            return
        assert sorted(sum(children,[]))==list(g)
        assert len(children)>=2
        v=sum(outside(u) for u in children)-outside(g)-(len(children)-1)*h
        audit.check(v)
        errs.append(abs(v-new[g]['dtc_bits']))
        for u in children:
            visit(tuple(u))
    visit(tuple(range(1,101)))
    assert set(new)==seen and max(errs)<TOL
    report['max_forward_error_bits']=float(max(errs))
    report['old']=branch_info(old);report['new']=branch_info(new)
    report['exact_count']=sum(r['exact'] for r in rows)
    report['large_nodes']=[]
    for r in rows:
        group=r['leaves']
        n=len(group)
        ix={u:i for i,u in enumerate(group)}
        orig={tuple(ix[j] for j in rec['side']): rec['ratio'] for rec in r['near']}
        parts=common_refinement(n,orig)
        assert [[group[j] for j in p] for p in parts]==r['initial_groups']
        if r['exact']:
            assert r['candidates']==2**(n-1)-1
            continue
        # Same trained model and tolerance, new MC sample and fresh search,
        # supplemented by known near cuts to avoid discarding candidates.
        k,c=model_cut(K[0],group)
        mu,se=means(k,c,random_orders(n,8*DRAWS,denominator_seed(group,1)),audit)
        vals=search(k,c,mu,audit,extra=orig.keys())
        vals.update(multistart(k,c,mu,audit))
        width=r['ratio_limit']-r['min_ratio']
        lim=min(vals.values())+width
        ext,_=close_sets(k,c,mu,{g:v for g,v in vals.items() if v<=lim},lim,audit)
        chosen={g:v for g,v in ext.items() if v<=min(ext.values())+width}
        updated=common_refinement(n,chosen)
        diff=abs(np.array(r['mu_bits'])[1:]/mu[1:]-1)
        rec=dict(size=n,main_n_near=len(orig),repeat_n_near=len(chosen),
            max_relative_denominator_difference=float(diff.max()),
            best_same=(min(orig,key=orig.get)==min(chosen,key=chosen.get)),
            same_refinement=parts==updated,repeat_children=[[group[i] for i in q] for q in updated])
        report['large_nodes'].append(rec)
        print('recheck',n,len(orig),len(chosen),rec['best_same'],rec['same_refinement'],max(diff))
    voxels,rois,_,names=reference()
    dominant=voxels.argmax(1)
    def inner(tree):
        return {g for g in tree if 1<len(g)<100}
    report['shared_proper_groups']=sorted(inner(old)&inner(new),key=lambda x:(len(x),x))
    report['profile']=[]
    for g in sorted(inner(new),key=lambda x:(-len(x),x)):
        ids=np.array(g)-1
        counts=np.bincount(dominant[ids],minlength=7)
        w=voxels[ids].sum(0);w=w/w.sum()
        report['profile'].append(dict(group=g,counts={str(j):int(t) for j,t in zip(names,counts) if t},
            fractions={str(j):float(t) for j,t in zip(names,w) if t}))
    for i,name in enumerate(names):
        support=set(np.flatnonzero(dominant==i)+1)
        report[str(name)]={}
        for label,tree in [('old',old),('new',new)]:
            def jac(g):return len(support&set(g))/len(support|set(g))
            best=min(inner(tree),key=lambda g:(-jac(g),len(g),g))
            report[str(name)][label]=dict(leaves=best,hit=len(support&set(best)),target=len(support),jaccard=jac(best))
    report['audit']=audit.__dict__
    (OUT/'checks.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    verify()
