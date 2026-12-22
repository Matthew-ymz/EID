"""Rebuild the full tree using only A A^T for every fit, without any noise or jitter."""
from pathlib import Path
import sys
import json
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from tree import solve, ids, TOL
from rest import N, half


def run():
    with np.load(OUT/'maps.npz') as f:
        maps = np.concatenate((f['a'][None],f['boot']))
    assert maps.shape == (33,N,N)
    ranks = np.linalg.matrix_rank(maps)
    assert min(ranks)==N
    covs = maps @ maps.transpose(0,2,1)
    np.linalg.cholesky(covs)
    precision = np.linalg.inv(covs)
    root, diag, stats, audit = solve(precision[0],precision[1:])
    rows = []
    for node in root.nodes():
        rows.append(dict(leaves=ids(node.block),children=[ids(c.block) for c in node.children],
                         dtc_bits=None if node.is_leaf else float(node.score), **diag.get(node.block,{})))
    report = dict(method='deterministic linear map, independent N(0,1) inputs, output conditional DTC',
                  units='bit', min_rank=int(min(ranks)), max_cov_condition=float(np.linalg.cond(covs).max()),
                  stats=stats, audit=audit, bootstrap=len(maps)-1,
                  contracted=sum(x.get('contracted',False) for x in diag.values()),
                  tree=rows)
    (OUT/'tree.json').write_text(json.dumps(report,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')
    nodes = [r for r in rows if r['children']]
    assert sorted(r['leaves'][0] for r in rows if not r['children'])==list(range(1,N+1))
    # Independent check from forward Gaussian entropies using complementary sets.
    V = covs[0]
    def h_out(u):
        outside=sorted(set(range(N)) - {i-1 for i in u})
        return half(V[np.ix_(outside,outside)]) if outside else 0.
    h = half(V)
    errors=[]
    for n in nodes:
        children=n['children']
        assert sorted(sum(children,[]))==n['leaves']
        val=sum(h_out(c) for c in children)-h_out(n['leaves'])-(len(children)-1)*h
        errors.append(abs(n['dtc_bits']-val))
    total = h + .5*np.log2(np.diag(precision[0])).sum()
    closure = sum(r['dtc_bits'] for r in nodes)-total
    assert max(errors)<TOL and abs(closure)<TOL
    summary=dict(dtc_bits=float(total), closure_bits=float(closure),max_complement_error_bits=float(max(errors)),
                 internal=len(nodes),multi=sum(len(n['children'])>=3 for n in nodes),
                 branching=sum(sum(len(c)>1 for c in n['children'])>=2 for n in nodes))
    print(summary)
    print(audit)
    (OUT/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    run()
