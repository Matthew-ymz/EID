"""Paired noise-strength sensitivity on the frozen synthetic channel."""
import argparse,hashlib,importlib.metadata,json,math,os,platform,sys,time
from pathlib import Path
import numpy as np
import run
old=run.old
LEVELS=(.1,.2,.4,.6,.8,1.)
SEEDS=tuple(range(20000,20030))

def task(i):
    if not 0<=i<180:raise ValueError(i)
    return LEVELS[i//30],SEEDS[i%30]

def evaluate(i,truth):
    import torch
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures
    torch.set_num_threads(1)
    with torch.no_grad():torch.nn.Linear(2,2)(torch.zeros((8,2)))
    sigma,seed=task(i);n=8000;rho=.5
    cfg=old.ExperimentConfig(n_samples=n,rho=rho,noise_sd=sigma,seeds=(seed,),intervention_samples=n,mlp_epochs=120,oracle_nodes=96,oracle_y_points=3000)
    start=time.monotonic();x,y=old.simulate_observational_data(cfg,seed=seed);xd,yd,eps=old.sample_intervention_channel(cfg,seed=seed)
    w=old.estimate_product_density_ratio_knn(x,k=20,seed=seed)
    results={}
    def add(name,xx,yy,weight=None):results[name]=float(old._tm_ei(xx,yy,degree=5,sample_weight=weight)['mi_hat'])
    add('rw',x,y,w); add('oracle_tm',xd,yd)
    fit=old._fit_mlp(x,y,cfg,seed=seed);pred=fit.predict(xd)
    add('mlp_original',xd,(pred+fit.residual_sd*eps).reshape(-1,1))
    add('mlp_known_noise',xd,(pred+sigma*eps).reshape(-1,1))
    predict,sd,mlp_meta=run.select_mlp(x,y,seed);add('mlp_selected',xd,(predict(xd)+sd*eps).reshape(-1,1))
    predict,sd,poly_meta=run.select_polynomial(x,y,seed);add('poly_selected',xd,(predict(xd)+sd*eps).reshape(-1,1))
    if not all(math.isfinite(v) for v in results.values()):raise ValueError('nonfinite')
    source=Path(__file__).resolve();files=[source,source.parent/'run.py',source.parent/'legacy/rw_ei/reweighted_ei_experiment.py',source.parent/'legacy/rw_ei/transport_map_density.py']
    return {'task':i,'sigma':sigma,'seed':seed,'n':n,'rho':rho,'unit':'bits','truth':truth[str(sigma)]['ei_bits'],'estimates':results,
            'diagnostics':{'rw':run.diagnostics(w,x),'mlp_residual_sd':fit.residual_sd,'mlp_selected':mlp_meta,'poly_selected':poly_meta},
            'elapsed_seconds':time.monotonic()-start,'software':{'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in ('numpy','scipy','pandas','torch','scikit-learn')}},
            'source_sha256':{str(p.relative_to(source.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);p.add_argument('--truth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=evaluate(a.task,json.loads(a.truth.read_text()));a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));os.replace(tmp,a.output);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
