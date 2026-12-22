"""Adaptive Multiway RPT using the project's certified Gaussian cut tree for every minimum."""
import json, os, sys, time
from pathlib import Path
import numpy as np
from rest import HERE, EID, N, diag, half
LIB=Path(os.getenv('MULTIWAY_DIR',EID.parent/'eid-multitarget-research/experiments/ci_bieid'))
sys.path.insert(0,str(LIB))
import multiway_spt as mw

TOL=1e-10
def score(K):
    return mw.gaussian_multiway_score(K,syn_tolerance_bits=TOL)

def solve(prec,replicas):
    """Same steps as build_adaptive_bootstrap_multiway_tree. Re-use the certified
    cut-tree minimum in place of the scalar Python Queyranne bootstrap inner loop."""
    st=time.time()
    stats={}; main=score(prec); reps=[score(k) for k in replicas]; diagnostics={}
    def cut(group,fun):
        return mw.pairwise_min_cut_matrix(sorted(group),mw.bipartition_from_multiway(fun),stats=stats)
    def visit(j):
        if len(j)==1:return mw.Node(j)
        elems,lam,opt,cuts=cut(j,main)
        se=float(np.std([cut(j,b)[2] for b in reps],ddof=1))
        parts=mw._ultrametric_refinement_and_verify(elems,lam,cuts,opt+2*se+TOL)
        diagnostics[j]=dict(min_bits=opt,se_min_bits=se,before=len(parts))
        print('size',len(j),'parts',list(map(len,parts)),round(time.time()-st,2),flush=True)
        children=[]
        for p in parts:
            c=visit(p)
            if not c.is_leaf:
                pieces=tuple(gc.block for gc in c.children)
                limit=max(TOL,2*float(np.std([b(pieces) for b in reps],ddof=1)))
                diagnostics[p].update(contract_limit=limit,contracted=bool(c.score<=limit))
                if c.score<=limit:
                    children.extend(c.children);continue
            children.append(c)
        children.sort(key=lambda c:min(c.block))
        return mw.Node(j,tuple(children),main(tuple(c.block for c in children)))
    root=visit(frozenset(range(len(prec))))
    audits=[f.audit for f in [main]+reps]
    audit=dict(tolerance_bits=TOL,minimum_bits=min(u['minimum_bits'] for u in audits),
        negative_count=sum(u['negative_count'] for u in audits),count=sum(u['count'] for u in audits))
    return root,diagnostics,stats,audit

def info(tree,a,d):
    """Common forward Gaussian EI evaluated with the original map, allowing correlated noise."""
    cov=a@a.T+d
    def ei(ids):
        ix=np.ix_(sorted(ids),sorted(ids))
        return half(cov[ix])-half(d[ix]) if ids else 0.
    full=ei(tree.block)
    costs={node.block:full-ei(tree.block-node.block) for node in tree.nodes()}
    residual={node.block:costs[node.block]-sum(costs[c.block] for c in node.children)
              for node in tree.nodes() if not node.is_leaf}
    leaves=sum(costs[node.block] for node in tree.nodes() if node.is_leaf)
    total=sum(residual.values()); gap=full-total-leaves
    assert abs(gap)<TOL
    out=dict(ei=full,leaf_sum=leaves,psi_sum=total,closure=gap,min_psi=min(residual.values()),
             negative=int(sum(x<-TOL for x in residual.values())),inside_tol=int(sum(-TOL<=x<0 for x in residual.values())))
    return costs,residual,out

def ids(j):
    return [int(i)+1 for i in sorted(j)]

def run():
    z=np.load(HERE/'model.npz'); a=z['a'];d=z['d']
    prec=np.linalg.inv(a@a.T+diag(d))
    tree,diagnostics,stats,audit=solve(prec,z['boot'])
    m,r,primary=info(tree,a,diag(d)); mf,rf,alt=info(tree,a,d)
    check=max(abs(u.score-r[u.block]) for u in tree.nodes() if not u.is_leaf)
    assert check<TOL and primary['negative']==0
    nodes=list(tree.nodes())
    assert sorted(i for u in nodes if u.is_leaf for i in u.block)==list(range(N))
    internal=[u for u in nodes if not u.is_leaf]
    assert all(set.union(*(set(v.block) for v in u.children))==u.block and
        sum(len(v.block) for v in u.children)==len(u.block) for u in internal)
    out=dict(primary=primary,correlated_fixed_tree=alt,forward_max_error_bits=check,stats=stats,
        audit=audit,bootstrap=len(z['boot']),internal=len(internal),multi=sum(len(c.children)>2 for c in internal),
        contracted=sum(x.get('contracted',False) for x in diagnostics.values()))
    print(json.dumps(out,indent=2,default=lambda x:x.item()))
    out['tree']=[dict(id=i+1,leaves=ids(u.block),children=[ids(c.block) for c in u.children],
        psi=r.get(u.block),conditional_ei=m[u.block],full_noise_psi=rf.get(u.block),
        full_noise_conditional_ei=mf[u.block],**diagnostics.get(u.block,{})) for i,u in enumerate(nodes)]
    (HERE/'tree.json').write_text(json.dumps(out,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
if __name__=='__main__':run()
