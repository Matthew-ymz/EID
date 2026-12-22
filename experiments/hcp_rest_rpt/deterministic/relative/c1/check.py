"""Verify c=1 trees using complementary block entropies. Test local search and MC sensitivity."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent.parent)]
from run import (model_cut, TOL, RATIO_TOL, Audit, half, means, random_orders, denominator_seed,
                 DRAWS, common_refinement, close_sets, evaluate)
from expand import descent
from compare import get_tree,branch_info,reference


def checks(mode):
    folder=HERE/mode
    tree=get_tree(folder)
    rec=json.loads((folder/'tree.json').read_text())
    search=json.loads((folder/'search.json').read_text())
    maps=HERE.parent.parent/'maps.npz'
    assert rec['maps_sha256']==hashlib.sha256(maps.read_bytes()).hexdigest()
    a=np.load(maps)['a']
    assert np.linalg.matrix_rank(a)==100
    rpt=mode=='rpt'
    readout=mode=='spt_readout'
    field='dtc_bits' if rpt else 'tc_bits'
    sigma=.1 if readout else 0.
    m=a@a.T if rpt else a.T@a+sigma**2*np.eye(len(a))
    k=np.linalg.inv(m)
    rng=np.random.default_rng(20261224)
    audit=Audit()
    assert rec['bootstrap_multiplier']==1 and rec['n_boot']==32
    root=tuple(range(1,101))
    seen=set(); errors=[]
    def outside(j):
        b=np.array(sorted(set(root)-set(j)),dtype=int)-1
        if not len(b): return 0.
        if rpt:return half(m[np.ix_(b,b)])
        # From forward EI: log pseudo-volume of the omitted columns with readout.
        sv=np.linalg.svd(a[:,b],compute_uv=False)
        return .5*np.log2(sv*sv+sigma*sigma).sum()
    total=outside(())
    def visit(j):
        assert j not in seen
        seen.add(j)
        node=tree[j]
        kids=node['children']
        if not kids:
            assert len(j)==1
            return
        assert sorted(sum(kids,[]))==list(j)
        v=sum(outside(c) for c in kids)-outside(j)-(len(kids)-1)*total
        audit.check(v)
        errors.append(abs(node[field]-v))
        for child in kids:visit(tuple(child))
    visit(root)
    assert seen==set(tree)
    assert max(errors)<TOL and abs(rec['closure_bits'])<TOL
    report=dict(mode=mode,tree=branch_info(tree),max_node_error_bits=float(max(errors)),
                exact_count=sum(r['exact'] for r in search),large=[],contracted=rec['contracted'])
    high=max(search,key=lambda r:len(r['initial_groups']))
    report['widest']=dict(n=high['n'],groups=len(high['initial_groups']),near=len(high['near']),
        singles=sum(len(c)==1 for c in high['initial_groups']),bit_value=high['raw_bits'])
    for row in search:
        n=row['n']; group=row['leaves']
        width=row['se_min_ratio']+RATIO_TOL
        assert abs(row['min_ratio']+width-row['ratio_limit'])<1e-12
        assert abs(np.std(row['bootstrap_min'],ddof=1)-row['se_min_ratio'])<1e-12
        idx={q:i for i,q in enumerate(group)}
        orig={tuple(idx[v] for v in item['side']):item['ratio'] for item in row['near']}
        parts=common_refinement(n,orig)
        assert [[group[i] for i in p] for p in parts]==row['initial_groups']
        if row['exact']:
            assert row['candidates']==2**(n-1)-1
            continue
        kk,cc=model_cut(k,group)
        mu=np.asarray(row['mu_bits'])
        finals=[descent(kk,cc,mu,tuple(sorted(rng.permutation(n)[:rng.integers(2,n//2+1)])),audit)
                for _ in range(128)]
        extra={g:v for g,v in finals if v<=row['ratio_limit'] and g not in orig}
        near,_=close_sets(kk,cc,mu,extra,row['ratio_limit'],audit)
        joined=orig | near
        updated=common_refinement(n,[g for g,v in joined.items() if v<=min(joined.values())+width])
        # Independent denominator draw: re-evaluate known near cuts and random optima.
        mm,_=means(kk,cc,random_orders(n,8*DRAWS,denominator_seed(group,1)),audit)
        vals=evaluate(kk,cc,set(joined)|{g for g,v in finals},mm,audit)
        lim=min(vals.values())+width
        ext,_=close_sets(kk,cc,mm,{g:v for g,v in vals.items() if v<=lim},lim,audit)
        mc=common_refinement(n,[g for g,v in ext.items() if v<=min(ext.values())+width])
        summary=dict(n=n,extra_start_count=128,extra_near=len(set(near)-orig.keys()),
                     random_best=float(min(v for g,v in finals)),main_best=row['min_ratio'],
                     random_same=updated==parts,mc_same=mc==parts,mc_count=len(ext),
                     mc_size=sorted(list(map(len,mc)),reverse=True),
                     random_size=sorted(list(map(len,updated)),reverse=True))
        print(mode,summary,flush=True)
        report['large'].append(summary)
    old=get_tree(HERE.parent)
    def proper(t):return {k for k in t if 1<len(k)<100}
    report['same_as_rpt_c2']=sorted(proper(old)&proper(tree),key=lambda x:(len(x),x))
    vox,rois,_,names=reference()
    labels=vox.argmax(1)
    report['branches']=[]
    for g in sorted(proper(tree),key=lambda j:(-len(j),j)):
        ids=np.array(g)-1
        counts=np.bincount(labels[ids],minlength=7)
        w=vox[ids].sum(0);w/=w.sum()
        report['branches'].append(dict(group=g,counts={str(j):int(t) for j,t in zip(names,counts) if t},
            fractions={str(j):float(t) for j,t in zip(names,w) if t}))
    for i,name in enumerate(names):
        target=set(np.flatnonzero(labels==i)+1)
        def jac(g):return len(target&set(g))/len(target|set(g))
        z=min(proper(tree),key=lambda g:(-jac(g),len(g),g))
        report[str(name)]=dict(leaves=z,hit=len(target&set(z)),target=len(target),jaccard=jac(z))
    report['audit']=audit.__dict__
    (folder/'check.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(mode,report['tree']['internal'],report['widest'],max(errors))
if __name__=='__main__':checks(sys.argv[1])
