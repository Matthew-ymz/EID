"""Paired synthetic benchmark for reader, density ratios and score correction."""
import sys,json,time,hashlib,os,argparse
from pathlib import Path
import numpy as np
from scipy.special import ndtri
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(Path(__file__).parent)]
from run import samples
from rw_ei import reweighted_ei_experiment as old
from reader_regularized import estimate

def run(index,output):
    source=root/'results/cluster_603466/factorial'/f'task_{index+270}.json'
    b=json.loads(source.read_text());n=b['n'];rho=b['rho'];seed=b['seed']
    assert b['role']=='confirm' and b['mechanism']=='original'
    x,y=samples(n,rho,seed,'original')
    z=ndtri(np.clip((x+1)/2,1e-10,1-1e-10));rho_hat=float(np.clip(np.corrcoef(z.T)[0,1],-.995,.995))
    weights={'knn':old.estimate_product_density_ratio_knn(x,k=20,seed=seed),
             'copula':old.gaussian_copula_true_weights(x,rho=rho_hat),
             'known_ratio':old.gaussian_copula_true_weights(x,rho=rho)}
    result={}
    for name,w in weights.items():
        st=time.monotonic();result[name]=estimate(x,y,w,seed,assisted=(name=='copula'))
        result[name]['ess_over_n']=float(np.sum(w)**2/(n*np.sum(w*w)))
        result[name]['seconds']=time.monotonic()-st
    obj={'task':index,'seed':seed,'n':n,'rho':rho,'estimated_copula_rho':rho_hat,'truth_bits':b['truth'],
         'baseline':{k:b['estimates'][k] for k in ('rw','mlp_original','true_weight','oracle_tm')},
         'reader_results':result,'unit':'bits','base_record_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
         'algorithm_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).parent/'reader_regularized.py')}}
    tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(tmp,output)
    return obj

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--start',type=int,default=0);ap.add_argument('--end',type=int,default=270);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for i in range(a.start,a.end):
        path=a.out/f'task_{i:03d}.json'
        if path.exists():continue
        t=time.monotonic();obj=run(i,path);print(i,obj['n'],obj['rho'],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main()
