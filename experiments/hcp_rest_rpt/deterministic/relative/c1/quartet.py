"""Fixed four-ROI comparison. Does not measure rediscovery of the parent subset."""
import json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cut import Audit, exhaustive, all_cuts, RATIO_TOL, common_refinement

def run():
    z=np.load(HERE.parent.parent/'maps.npz')
    a=np.concatenate([z['a'][None],z['boot']])
    g=[4,20,25,92]
    i=np.array(g)-1
    result={}
    audit=Audit()
    expected=[[4,25],[20,92]]
    for mode in ('rpt','spt_limit','spt_readout'):
        c=(a@a.transpose(0,2,1) if mode=='rpt' else a.transpose(0,2,1)@a)
        if mode=='spt_readout':c+=np.eye(100)*.01
        blocks=np.linalg.inv(c)[:,i[:,None],i]
        indices=all_cuts(len(g))
        choices=np.concatenate([np.array([list(row)+[-1]*(2-len(row)) for row in batch]) for batch in indices])
        def members(p):return [g[j] for j in p if j>=0]
        raw=[]; ratio=[]
        for b in blocks:
            mu,rs=exhaustive(b,np.linalg.inv(b),indices,audit)
            raw.append(np.concatenate([r*mu[k+1] for k,r in enumerate(rs)]))
            ratio.append(np.concatenate(rs))
        raw=np.array(raw);ratio=np.array(ratio)
        best=np.argmin(ratio,axis=1)
        k=best[0]
        assert members(choices[k])==expected[0]
        width=ratio[1:].min(1).std(ddof=1)+RATIO_TOL
        tree=json.load(open(HERE/mode/'tree.json'))['tree']
        found=next(node for node in tree if node['leaves']==g)
        assert sorted(found['children'])==expected
        assert abs(found['min_ratio']-ratio[0,k])<1e-10
        result[mode]=dict(pairing=expected,raw_bits=float(raw[0,k]),ratio=float(ratio[0,k]),
            best_count_given_quartet=int((best[1:]==k).sum()),n_boot=32,
            only_near_count_given_quartet=int(np.sum((best[1:]==k)&
                (((ratio[1:]-ratio[1:].min(1)[:,None])<=width).sum(1)==1))))
    result['audit']=audit.__dict__
    print(result)
    (HERE/'quartet.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':run()
