"""Compare pilot algorithm against native adaptive routine on small sets and audit saved tree."""
from tree import *

z=np.load(HERE/'model.npz')
d=z['d']; a=z['a']
K=np.linalg.inv(a@a.T+diag(d))
rng=np.random.default_rng(903)
for n in (5,7,9):
    ix=rng.choice(N,n,replace=False)
    x=K[np.ix_(ix,ix)]; b=z['boot'][:6,ix][:,:,ix]
    u,dx,_,audit=solve(x,b)
    native=[score(x)]+[score(y) for y in b]
    v,dy=mw.build_adaptive_bootstrap_multiway_tree(range(n),native[0],native[1:],tol=TOL)
    assert {t.block for t in u.nodes()}=={t.block for t in v.nodes()}
    for j,jx in dx.items():
        jy=dy[tuple(sorted(j))]
        assert abs(jx['se_min_bits']-jy['se_f_star'])<TOL
        assert abs(jx['min_bits']-jy['f_star'])<TOL
    print(n,'verified',audit,'native negatives',sum(s.audit['negative_count'] for s in native))
r=json.loads((HERE/'tree.json').read_text())
nodes={tuple(u['leaves']):u for u in r['tree']}
seen=set()
def check(j):
    i=nodes[tuple(j)]
    assert i['id'] not in seen
    seen.add(i['id'])
    if len(j)==1:return
    assert sorted(sum(i['children'],[]))==list(j)
    for k in i['children']:check(k)
    for name,score_key in [('conditional_ei','psi'),('full_noise_conditional_ei','full_noise_psi')]:
        assert abs(i[name]-sum(nodes[tuple(c)][name] for c in i['children'])-i[score_key])<TOL
check(list(range(1,101)))
assert len(seen)==len(nodes)
branches=[i for i in nodes.values() if i['children']]
print('Branches with multiple nonleaf children',[(len(i['leaves']),list(map(len,i['children']))) for i in branches if sum(len(j)>1 for j in i['children'])>1])
print('A2 vs full',[(len(i['leaves']),round(i['psi'],3),round(i['full_noise_psi'],3)) for i in branches])

# Independent residual estimate from B using the same A weights and frozen splits.
rows=r['tree']
def rebuild(ix):
    i=nodes[tuple(ix)]
    return mw.Node(frozenset(j-1 for j in ix),tuple(rebuild(t) for t in i['children']))
fixed=rebuild(range(1,N+1))
_,test_signed,summary=info(fixed,a,z['t'])
_,test_diag,control=info(fixed,a,diag(z['t']))
summary['same_negative']=sum(bool(row['full_noise_psi'] < -TOL and
   test_signed[frozenset(i-1 for i in row['leaves'])]<-TOL) for row in branches)
summary['diag_control']=control
summary['splits']=[dict(node=row['id'],diag=test_diag[frozenset(i-1 for i in row['leaves'])],
    full=test_signed[frozenset(i-1 for i in row['leaves'])]) for row in branches]
if control['negative']:
    raise ArithmeticError((control['min_psi'],-TOL,control['negative']))
(HERE/'fixed_B.json').write_text(json.dumps(summary,indent=1)+'\n')
