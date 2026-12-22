"""Reuse the noiseless covariance. Inspect all near cuts and exhaust small HCP nodes."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare import OUT, get_tree, reference

TOL = 1e-10
audit = dict(count=0, minimum_bits=float('inf'), inside_tol=0, below_tol=0, tolerance_bits=TOL)


def check(x):
    audit['count'] += x.size
    audit['minimum_bits'] = min(audit['minimum_bits'],float(x.min()))
    audit['inside_tol'] += int(((x<0)&(x>=-TOL)).sum())
    audit['below_tol'] += int((x < -TOL).sum())
    if not np.isfinite(x).all() or audit['below_tol']:
        raise ArithmeticError((audit['minimum_bits'],-TOL,audit['below_tol']))


class Cut:
    def __init__(self, K, node):
        self.j = np.array(node)
        self.k = K[np.ix_(self.j-1,self.j-1)]
        self.c = np.linalg.inv(self.k)
        self.w = .5*np.log2(np.diag(self.k)*np.diag(self.c))
        check(self.w)
        assert self.w.min()>TOL

    def scores(self, ids):
        # Jacobi determinant identity: f(S) = 1/2 log2 det(C_SS) det(K_SS).
        ix = (ids[:,:,None],ids[:,None,:])
        f = sum(np.log2(np.diagonal(np.linalg.cholesky(m[ix]),axis1=1,axis2=2)).sum(1)
                for m in (self.k,self.c))
        check(f)
        s = self.w[ids].sum(1)
        phi = f/np.minimum(s,self.w.sum()-s)
        assert phi.max()<=1+TOL
        return f,phi

    def fixed(self, leaves):
        ids = np.flatnonzero(np.isin(self.j,leaves))
        f,q = self.scores(ids[None,:])
        return dict(leaves=sorted(map(int,leaves)),f=float(f[0]),phi=float(q[0]),
                    volume=float(self.w[ids].sum()),total=float(self.w.sum()))

    def exhaustive(self):
        result=[]
        for k in range(1,len(self.j)//2+1):
            ids = np.array(list(combinations(range(len(self.j)),k)))
            if 2*k==len(self.j):
                ids=ids[ids[:,0]==0]
            f,q = self.scores(ids)
            result.append(dict(k=k,count=len(ids),mean_bits=float(f.mean()),
                               min_f=self.fixed(self.j[ids[f.argmin()]]),
                               min_phi=self.fixed(self.j[ids[q.argmin()]])))
        assert sum(x['count'] for x in result)==2**(len(self.j)-1)-1
        return result

    def near(self, row):
        # Every near cut is a union of blocks of their common refinement.
        # Because there was no postorder contraction we can enumerate those unions.
        groups = sorted(row['children'],key=len)
        bound = row['min_bits'] + 2*row['se_min_bits'] + TOL
        near=[]
        for mask in range(1,2**(len(groups)-1)):
            side=[i for p,g in enumerate(groups) if mask>>p&1 for i in g]
            if len(side)*2>len(self.j):
                side=list(set(self.j)-set(side))
            value=self.fixed(side)
            if value['f']<=bound:
                near.append(value)
        assert abs(min(s['f'] for s in near)-row['min_bits'])<TOL
        sig = {i:tuple(i in n['leaves'] for n in near) for i in self.j}
        assert len(set(sig.values()))==len(groups)
        return dict(size=len(self.j),near=near,threshold=bound,best=row['min_bits'],
                    singleton=float(self.w.min()),n_candidates=2**(len(groups)-1)-1)


def run():
    A=np.load(OUT/'maps.npz')['a']
    K=np.linalg.inv(A@A.T)
    tree=get_tree(OUT)
    assert json.loads((OUT/'tree.json').read_text())['contracted']==0
    rows=[];small={}
    for j in sorted(tree,key=lambda j:-len(j)):
        if len(j)==1: continue
        f=Cut(K,j)
        rows.append(f.near(tree[j]))
        if len(j) in (4,7,17):
            assert str(len(j)) not in small
            small[str(len(j))]=f.exhaustive()
    early=[r for r in rows if r['size']>22]
    assert len(early)==21 and sum(len(r['near']) for r in early)==78
    assert all(len(c['leaves'])==1 for r in early for c in r['near'])
    f=Cut(K,range(1,101))
    voxels,_,_,names=reference()
    reference_sets={n:f.fixed(np.where(voxels.argmax(1)==i)[0]+1) for i,n in enumerate(names)}
    reference_sets['pair30_53']=f.fixed([30,53])
    pairs=np.array(list(combinations(range(100),2)))
    values,_=f.scores(pairs)
    cheapest_pair=f.fixed(f.j[pairs[values.argmin()]])
    print(audit, rows[0],rows[21],cheapest_pair)
    for n,q in small.items():
        print(n,min((r['min_f'] for r in q),key=lambda x:x['f']),
              min((r['min_phi'] for r in q),key=lambda x:x['phi']))
    print('k=4 in 17',small['17'][3])
    for n in ['Vis','SomMot','pair30_53']: print(n,reference_sets[n])
    report=dict(audit=audit,near_cuts=rows,small=small,root_reference=reference_sets,
                cheapest_pair=cheapest_pair)
    (HERE/'audit.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
