"""Find the whole one-flip connected component(s) of the near-optimal cuts reached by search."""
import numpy as np
from cut import RATIO_TOL, canon, cuts


def close_sets(k,c,mu,seeds,limit,audit):
    # The matrix determinant lemma gives all add/drop scores for one side.
    n=len(k)
    near=dict(seeds)
    todo=list(near)
    evaluated=0
    while todo:
        j=todo.pop()
        first=np.asarray(j)
        mask=np.ones(n,bool)
        mask[first]=False
        other=np.flatnonzero(mask)
        change=np.empty(n)
        for step,b in enumerate((c,k)):
            a=b[np.ix_(first,first)]
            inv=np.linalg.inv(a)
            cross=b[np.ix_(first,other)]
            ratio=b.diagonal()[other]-np.einsum('ij,ij->j',cross,inv@cross)
            if not step:
                change[first]=inv.diagonal()
                change[other]=ratio
            else:
                change[first]*=inv.diagonal()
                change[other]*=ratio
        f=near[j]*mu[len(j)]
        sizes=len(j)+np.where(mask,1,-1)
        sizes=np.minimum(sizes,n-sizes)
        valid=np.flatnonzero(sizes)
        w=audit.check(f+.5*np.log2(change[valid]))
        ids=valid[w/mu[sizes[valid]]<=limit+RATIO_TOL]
        evaluated+=len(valid)
        for i in ids:
            g=canon(set(j)^{int(i)},n)
            if g in near:continue
            score=float(cuts(k,c,np.array([g]),audit)[0]/mu[len(g)])
            if score<=limit:
                near[g]=score
                todo.append(g)
    return near,evaluated


def descent(k,c,mu,seed,audit):
    n=len(k)
    g=seed
    for _ in range(3*n):
        f=cuts(k,c,np.array([g]),audit)[0]
        mask=np.zeros(n,bool)
        mask[list(g)]=True
        change=np.ones(n)
        for q in [mask,~mask]:
            ii=np.flatnonzero(q)
            for b in (k,c):
                change[ii]*=np.linalg.inv(b[np.ix_(ii,ii)]).diagonal()
        sizes=len(g)+np.where(mask,-1,1)
        sizes=np.minimum(sizes,n-sizes)
        valid=np.flatnonzero(sizes)
        f2=audit.check(f+.5*np.log2(change[valid]))
        ratio=f2/mu[sizes[valid]]
        if min(ratio)>=f/mu[len(g)]-RATIO_TOL:
            return g,float(f/mu[len(g)])
        g=canon(set(g)^{int(valid[ratio.argmin()])},n)
    raise ArithmeticError('nonconvergent descent')


def multistart(k,c,mu,audit,nstarts=512):
    n=len(k)
    rng=np.random.default_rng(20261223)
    results={}
    for i in range(nstarts):
        start=canon(rng.permutation(n)[:rng.integers(2,n//2+1)],n)
        g,v=descent(k,c,mu,start,audit)
        results[g]=v
    return results
