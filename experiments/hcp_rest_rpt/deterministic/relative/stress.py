"""Independent random starts for checking local search on the three large parents."""
from run import OUT, matrices, model_cut, Audit, np, json
from cut import canon,cuts,RATIO_TOL,common_refinement
from expand import close_sets, descent

def run():
    V,K=matrices()
    audit=Audit()
    rng=np.random.default_rng(20261223)
    out=[]
    for r in json.load(open(OUT/'search.json')):
        if r['exact']:continue
        group=r['leaves']
        k,c=model_cut(K[0],group)
        n=len(k)
        mu=np.asarray(r['mu_bits'])
        lim=r['ratio_limit']
        ids={v:i for i,v in enumerate(group)}
        s0={tuple(ids[i] for i in e['side']):e['ratio'] for e in r['near']}
        finals=[descent(k,c,mu,canon(rng.permutation(n)[:rng.integers(2,n//2+1)],n),audit)
                for _ in range(128)]
        extras={q:v for q,v in finals if v<=lim and q not in s0}
        more=close_sets(k,c,mu,extras,lim,audit)[0] if extras else {}
        new=common_refinement(n,set(s0)|set(more))
        rec=dict(n=n,random_starts=len(finals),random_best=min(v for q,v in finals),
                 search_best=r['min_ratio'],n_extra_near=len(set(more)-s0.keys()),
                 same_refinement=new==common_refinement(n,s0),
                 refinement=[[group[j] for j in block] for block in new])
        print(n,rec['random_best'],rec['search_best'],rec['n_extra_near'],rec['same_refinement'],[len(x) for x in new if len(x)>1])
        out.append(rec)
    (OUT/'stress.json').write_text(json.dumps(dict(nodes=out,audit=audit.__dict__),indent=1)+'\n')

if __name__=='__main__':
    run()
