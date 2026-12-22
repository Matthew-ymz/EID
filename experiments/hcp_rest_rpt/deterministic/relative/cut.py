"""Same-size normalized Gaussian RPT. All indices in this file are local and zero based."""
from itertools import combinations
import math
import numpy as np

TOL = 1e-10  # bits, numerical audit only
RATIO_TOL = 1e-10
EXACT = 17
DRAWS = 2048


class Audit:
    def __init__(self):
        self.tolerance_bits = TOL
        self.count = self.negative_count = self.below = 0
        self.minimum_bits = math.inf

    def check(self, v):
        x = np.asarray(v)
        self.count += int(x.size)
        self.minimum_bits = min(self.minimum_bits, float(x.min()))
        self.negative_count += int((x < 0).sum())
        self.below += int((x < -TOL).sum())
        if self.below or not np.isfinite(x).all():
            raise ArithmeticError((self.minimum_bits, -TOL, self.below))
        return v


def half(m):
    return np.log2(np.diagonal(np.linalg.cholesky(m),axis1=-2,axis2=-1)).sum(-1)


def canon(ids,n):
    p = tuple(sorted(map(int,ids)))
    if len(p)*2 > n or (len(p)*2 == n and p[0] != 0):
        a = set(p)
        return tuple(i for i in range(n) if i not in a)
    return p


def indices(n,s):
    a = np.array(list(combinations(range(n),s)),dtype=int)
    return a[a[:,0]==0] if 2*s==n else a


def cuts(k,c,ix,audit):
    """Jacobi identity for the smaller side. Last two axes are a principal submatrix."""
    args=(ix[:,:,None],ix[:,None,:])
    return audit.check(half(k[args])+half(c[args]))


def all_cuts(n):
    return [indices(n,s) for s in range(1,n//2+1)]


def exhaustive(k,c,ids,audit):
    vals = [cuts(k,c,i,audit) for i in ids]
    mu = np.array([0.] + [v.mean() for v in vals])
    if min(mu[1:])<=TOL:
        raise ArithmeticError('Unresolved denominator')
    return mu, [v/m for v,m in zip(vals,mu[1:])]


def random_orders(n,draws,seed):
    # Uniform subsets at every k via prefixes of random permutations.
    rng=np.random.default_rng(seed)
    return np.argsort(rng.random((draws,n)),axis=1)[:,:n//2]


def means(k,c,orders,audit):
    n=len(k)
    values=[]
    for part in np.array_split(orders, math.ceil(len(orders)/256)):
        ix=(part[:,:,None],part[:,None,:])
        inc = sum(np.log2(np.diagonal(np.linalg.cholesky(b[ix]),axis1=-2,axis2=-1))
                  for b in (k,c))
        values.append(audit.check(np.cumsum(inc,axis=1)))
    f=np.vstack(values)
    mu=np.r_[0.,f.mean(0)]
    se=np.r_[0.,f.std(0,ddof=1)/np.sqrt(len(orders))]
    for s in (1,2):
        mu[s]=cuts(k,c,indices(n,s),audit).mean()
        se[s]=0.
    if min(mu[1:])<=TOL:
        raise ArithmeticError('Unresolved denominator')
    return mu,se


def sweep(k,c,audit):
    """Label-blind candidates. Greedy nested paths from every singleton and spectral sweeps."""
    n=len(k)
    family=set()
    for i in range(n):
        family.add((i,))
    family.update(combinations(range(n),2))
    # Build one path from each seed by minimizing the next cut at fixed size.
    for start in range(n):
        kk,cc=k.copy(),c.copy()
        indices_left=np.arange(n)
        v=start
        chosen=[]
        for size in range(1,n//2+1):
            chosen.append(int(indices_left[v]))
            if size>=3:
                family.add(canon(chosen,n))
            if size==n//2:
                break
            last=len(kk)-1
            if v!=last:
                for m in (kk,cc):
                    m[[v,last]]=m[[last,v]]
                    m[:,[v,last]]=m[:,[last,v]]
                indices_left[v],indices_left[last]=indices_left[last],indices_left[v]
            for m in (kk,cc):
                col=m[:-1,-1]
                m[:-1,:-1]-=np.outer(col,col)/m[-1,-1]
            kk,cc=kk[:-1,:-1],cc[:-1,:-1]
            v=int(np.argmin(kk.diagonal()*cc.diagonal()))
    # Spectral scores are only proposals. Every ranking uses the exact cut numerator.
    for b in (c,k):
        sd=np.sqrt(b.diagonal())
        w=(b/np.outer(sd,sd))**2
        np.fill_diagonal(w,0)
        deg=np.sqrt(w.sum(1))
        if np.any(deg==0):
            continue
        _,u=np.linalg.eigh(w/np.outer(deg,deg))
        for vec in (u[:,-5:-1]/deg[:,None]).T:
            perm=np.argsort(vec)
            for size in range(3,n-2):
                family.add(canon(perm[:size],n))
    return family


def evaluate(k,c,family,mu,audit):
    by_size={}
    for key in sorted(family):
        by_size.setdefault(len(key),[]).append(key)
    result={}
    for size, group in by_size.items():
        for offset in range(0,len(group),512):
            batch=group[offset:offset+512]
            v=cuts(k,c,np.array(batch),audit)/mu[size]
            result.update(zip(batch,map(float,v)))
    return result


def neighbors(group,n):
    side=set(group)
    for i in range(n):
        p=side^{i}
        if 0<len(p)<n:
            yield canon(p,n)


def search(k,c,mu,audit,extra=(),steps=16):
    """Re-run candidate generation in each bootstrap fit. Descend from diverse sizes."""
    n=len(k)
    values=evaluate(k,c,sweep(k,c,audit).union(extra),mu,audit)
    order=sorted(values,key=values.get)
    best_size={}
    for g in order:
        best_size.setdefault(len(g),g)
    active=set(order[:12]+list(best_size.values()))
    seen=set()
    for _ in range(steps):
        if not active:
            break
        nbr={g:list(neighbors(g,n)) for g in sorted(active)}
        seen.update(active)
        new=set().union(*map(set,nbr.values()))-values.keys()
        values.update(evaluate(k,c,new,mu,audit))
        active=set()
        for g,ns in nbr.items():
            h=min(ns,key=values.get)
            if values[h]+RATIO_TOL<values[g] and h not in seen:
                active.add(h)
    return values


def common_refinement(n,near):
    labels=np.zeros(n,dtype=int)
    for g in near:
        member=np.zeros(n,dtype=int)
        member[list(g)]=1
        _,labels=np.unique(2*labels+member,return_inverse=True)
    parts=sorted([tuple(map(int,np.flatnonzero(labels==i))) for i in np.unique(labels)])
    assert len(parts)>=2 and sorted(sum(parts,()))==list(range(n))
    return parts
