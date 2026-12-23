"""HCP conditional-DTC tree. Normalize only the binary search, never the stored bits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import perf_counter
import hashlib
import numpy as np
from expand import close_sets, multistart
from cut import (TOL,RATIO_TOL,EXACT,DRAWS,Audit,all_cuts,exhaustive,random_orders,
                 means,search,evaluate,common_refinement,half)

OUT = Path(__file__).resolve().parent
SEED = 20261222


def matrices():
    with np.load(OUT.parent/'maps.npz') as m:
        maps=np.concatenate((m['a'][None],m['boot']))
    assert maps.shape==(33,100,100)
    V=maps@maps.transpose(0,2,1)
    return V,np.linalg.inv(V)

def denominator_seed(group,repeat=0):
    return [SEED,repeat,*group]

def model_cut(k,group):
    a=np.array(group)-1
    b=k[np.ix_(a,a)]
    return b,np.linalg.inv(b)


def fit_one(args):
    ix,group,k=args
    n=len(group)
    c=np.linalg.inv(k)
    log=Audit()
    if n<=EXACT:
        ids=all_cuts(n)
        mu,values=exhaustive(k,c,ids,log)
        ix_best=int(np.argmin([x.min() for x in values]))
        opt=float(values[ix_best].min())
        return opt,log.__dict__
    perm=random_orders(n,DRAWS if ix else 8*DRAWS,denominator_seed(group))
    mu,se=means(k,c,perm,log)
    values=search(k,c,mu,log)
    if ix==0:
        return values,mu,se,log.__dict__
    # Independent search on every refit. Pass its best proposals back for cross-scoring.
    elite=sorted(values,key=values.get)[:24]
    return values[elite[0]],elite,mu,log.__dict__


def go(*, output=OUT, multiplier=2., mode='rpt', response_covariances=None):
    """K is output precision for RPT, posterior covariance (up to scale) for SPT."""
    t0=perf_counter()
    output.mkdir(exist_ok=True, parents=True)
    assert mode in ('rpt','spt_limit','spt_readout')
    if response_covariances is not None:
        if mode != 'rpt' or output.resolve() == OUT.resolve():
            raise ValueError('External response covariances require a separate RPT output directory')
        V=np.asarray(response_covariances,dtype=float)
        if (V.ndim!=3 or V.shape[0]!=33 or V.shape[1]!=V.shape[2] or V.shape[1]<2
                or not np.isfinite(V).all() or not np.allclose(V,V.swapaxes(1,2))):
            raise ValueError('Expected one symmetric covariance and 32 matched bootstrap covariances')
        np.linalg.cholesky(V)
        K=np.linalg.inv(V)
        method='DTC with binary selection divided by same-size mean cost'
        field='dtc_bits'
    elif mode=='rpt':
        V,K=matrices()
        method='DTC with binary selection divided by same-size mean cost'
        field='dtc_bits'
    else:
        with np.load(OUT.parent/'maps.npz') as z:
            A=np.concatenate([z['a'][None],z['boot']])
        assert A.shape==(33,100,100) and np.all(np.linalg.matrix_rank(A)==100)
        V=A.transpose(0,2,1)@A
        if mode=='spt_readout':
            # One independent standardized readout error per target.
            V=V+0.01*np.eye(100)
        K=np.linalg.inv(V)
        method=mode+' conditional TC with same-size normalized search'
        field='tc_bits'
    np.linalg.cholesky(K)
    audit=Audit()
    records=[]
    logrows=[]
    contracted=[]
    def add(log):
        for key in ['count','negative_count','below']:
            setattr(audit,key,getattr(audit,key)+log[key])
        audit.minimum_bits=min(audit.minimum_bits,log['minimum_bits'])

    def split(group):
        n=len(group)
        b=np.array(group)-1
        kk=K[:,b[:,None],b]
        k=kk[0];c=np.linalg.inv(k)
        extensions=0
        if n<=EXACT:
            ids=all_cuts(n)
            mu,val=exhaustive(k,c,ids,audit)
            best=float(min(v.min() for v in val))
            opt=[];se=np.zeros_like(mu)
            for h in kk[1:]:
                _,boot=exhaustive(h,np.linalg.inv(h),ids,audit)
                opt.append(float(min(v.min() for v in boot)))
            err=float(np.std(opt,ddof=1))
            limit=best+multiplier*err+RATIO_TOL
            select={tuple(map(int,s)):float(r) for ix,v in zip(ids,val)
                    for s,r in zip(ix[v<=limit],v[v<=limit])}
            count=sum(len(x) for x in ids)
        else:
            result=list(pool.map(fit_one,[(i,group,h) for i,h in enumerate(kk)]))
            vals,mu,se,log=result[0]
            add(log)
            extra=multistart(k,c,mu,audit)
            vals.update(extra)
            shared=set(sorted(vals,key=vals.get)[:24]).union(extra)
            for _,elite,_,log in result[1:]:
                shared.update(elite)
                add(log)
            vals.update(evaluate(k,c,shared-vals.keys(),mu,audit))
            # Same leading proposals from all model fits go into each bootstrap minimum.
            opt=[]
            for h,(initial,_,bm,_) in zip(kk[1:],result[1:]):
                vv=evaluate(h,np.linalg.inv(h),shared,bm,audit)
                opt.append(min(initial,min(vv.values())))
            err=float(np.std(opt,ddof=1))
            best=min(vals.values())
            limit=best+multiplier*err+RATIO_TOL
            seeds={g:v for g,v in vals.items() if v<=limit}
            extended,extensions=close_sets(k,c,mu,seeds,limit,audit)
            best=min(extended.values())
            limit=best+multiplier*err+RATIO_TOL
            select={g:v for g,v in extended.items() if v<=limit}
            count=len(vals)
        keys=sorted(select,key=lambda key:(select[key],key))
        parts=common_refinement(n,keys)
        def to_real(t):
            return tuple(group[i] for i in t)
        pieces=list(map(to_real,parts))
        row=dict(leaves=group,n=n,exact=n<=EXACT,candidates=count,neighbor_evaluations=extensions,min_ratio=best,
                 se_min_ratio=err,ratio_limit=limit,mu_bits=mu.tolist(),mu_mc_se_bits=se.tolist(),
                 bootstrap_min=opt,near=[dict(side=to_real(t),ratio=select[t],
                 bits=select[t]*float(mu[len(t)])) for t in keys],
                 initial_groups=pieces)
        print(f"n={n} best={len(keys[0])}|{n-len(keys[0])} ratio={best:.4f} band={multiplier*err:.4f} near={len(keys)} groups={sorted(map(len,pieces),reverse=True)} t={perf_counter()-t0:.1f}",flush=True)
        logrows.append(row)
        return pieces,row

    def budget(group):
        ix=np.array(group)-1
        return half(K[:,ix[:,None],ix])
    def visit(group,root=False):
        if len(group)==1:
            records.append(dict(leaves=group,children=[],**{field:None}))
            return [group]
        pieces,meta=split(group)
        kids=[]
        for child in pieces:
            kids.extend(visit(child))
        children=sorted(kids)
        scores=audit.check(sum(budget(c) for c in children)-budget(group))
        z=max(TOL,multiplier*float(scores[1:].std(ddof=1)))
        merge=bool(not root and scores[0]<=z)
        meta.update(raw_bits=float(scores[0]),contract_limit_bits=z,contracted=merge)
        if merge:
            contracted.append(group)
            return children
        records.append(dict(leaves=group,children=children,**{field:float(scores[0])},min_ratio=meta['min_ratio']))
        return [group]
    with ProcessPoolExecutor(max_workers=3) as pool:
        visit(tuple(range(1,V.shape[-1]+1)),True)
    total=half(V[0])+np.log2(K[0].diagonal()).sum()/2
    gap=float(sum(x[field] for x in records if x['children'])-total)
    assert abs(gap)<TOL
    source = ({'maps_sha256':hashlib.sha256((OUT.parent/'maps.npz').read_bytes()).hexdigest()}
              if response_covariances is None else {'response_sha256':hashlib.sha256(V.tobytes()).hexdigest()})
    result=dict(method=method,**source,
                seed=SEED,n_boot=32,bootstrap_multiplier=multiplier,exact_limit=EXACT,draws=DRAWS,main_draws=8*DRAWS,main_random_starts=512,
                **{'conditional_'+field:float(total)},closure_bits=gap,audit=audit.__dict__,
                contracted=contracted,tree=records)
    (output/'tree.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    (output/'search.json').write_text(json.dumps(logrows,indent=1,allow_nan=False)+'\n')
    print(len(records),gap,audit.__dict__)
if __name__=='__main__':
    go()
