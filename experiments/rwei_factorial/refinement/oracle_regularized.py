"""Paired Oracle readout check, no model-based extrapolation."""
import sys,json,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(Path(__file__).parent)]
from run import mechanism
from rw_ei import reweighted_ei_experiment as old
from reader_regularized import estimate

def main():
    records=[];t=time.monotonic()
    for mechanism_name,sigma,truth in [('original',.1,2.964246),('original',.3,1.547378822280678),('new',.3,1.6316541693533146)]:
        for seed in range(20000,20030):
            n=8000;xd=np.random.default_rng(seed+10009).uniform(-1,1,(n,2));eps=np.random.default_rng(seed+20011).normal(size=n)
            yd=(mechanism(xd,mechanism_name)+sigma*eps).reshape(-1,1)
            baseline=float(old._tm_ei(xd,yd,degree=5,sample_weight=None)['mi_hat'])
            revised=estimate(xd,yd,np.ones(n),seed)['ei_bits']
            records.append({'mechanism':mechanism_name,'sigma':sigma,'seed':seed,'n':n,'truth_bits':truth,'baseline_bits':baseline,'new_bits':revised})
        print(mechanism_name,sigma,'elapsed',round(time.monotonic()-t,1),flush=True)
    p=Path(__file__).parent/'oracle_regularized.json';p.write_text(json.dumps({'records':records,'unit':'bits','purpose':'exploratory validation of scalar reader; training/heldout 50/50; baseline full sample','wall_seconds':time.monotonic()-t},indent=2,allow_nan=False))
if __name__=='__main__':main()
