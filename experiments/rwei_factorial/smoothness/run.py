"""Paired dynamics complexity experiment, using the historical TM/MLP pipeline."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.special import ndtr
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'legacy'))
from rw_ei import reweighted_ei_experiment as old
FUNCS=('sin1','sin2','sin4','sin8','step')

def f(x,name):
 a,b=x.T
 if name=='step':return .8*(np.sign(np.sin(np.pi*a))+np.sign(np.sin(np.pi*b)))
 k=int(name[3:]);return .8*(np.sin(k*np.pi*a)+np.sin(k*np.pi*b))

def truth(name,nodes=128,ny=4000):
 if name=='step': z=np.array([-1.6,0,1.6]); w=np.array([.25,.5,.25])
 else:
  v=np.cos((np.arange(nodes)+.5)*np.pi/nodes);z=(.8*(v[:,None]+v[None,:])).ravel();w=np.full(len(z),1/len(z))
 y=np.linspace(-4,4,ny);p=np.empty(ny);const=.3*np.sqrt(2*np.pi)
 for i in range(0,ny,32):
  u=(y[i:i+32,None]-z)/.3;p[i:i+32]=(np.exp(-.5*u*u)@w)/const
 mass=np.trapz(p,y);p/=mass
 return float(-np.trapz(p*np.log2(np.maximum(p,1e-300)),y)-.5*np.log2(2*np.pi*np.e*.3**2))

def run(name,rho,seed):
 import torch
 torch.set_num_threads(1);n=8000
 rng=np.random.default_rng(seed);z=rng.multivariate_normal([0,0],[[1,rho],[rho,1]],size=n);x=2*ndtr(z)-1;y=(f(x,name)+.3*rng.normal(size=n))[:,None]
 xd=np.random.default_rng(seed+10009).uniform(-1,1,(n,2));eps=np.random.default_rng(seed+20011).normal(size=n);yd=(f(xd,name)+.3*eps)[:,None]
 zt=np.random.default_rng(seed+77701).multivariate_normal([0,0],[[1,rho],[rho,1]],size=n);xt=2*ndtr(zt)-1
 cfg=old.ExperimentConfig(n_samples=n,rho=rho,seeds=(seed,),intervention_samples=n,mlp_epochs=120)
 w=old.estimate_product_density_ratio_knn(x,k=20,seed=seed);wk=old.gaussian_copula_true_weights(x,rho=rho)
 fit=old._fit_mlp(x,y,cfg,seed=seed);yp=(fit.predict(xd)+fit.residual_sd*eps)[:,None]
 res={k:float(old._tm_ei(a,b,degree=5,sample_weight=c)['mi_hat']) for k,a,b,c in [('rw',x,y,w),('rw_known',x,y,wk),('mlp',xd,yp,None),('oracle',xd,yd,None)]}
 if not all(np.isfinite(v) for v in res.values()):raise ValueError('non-finite')
 return {'name':name,'rho':rho,'seed':seed,'estimates':res,'mlp_target_rmse':float(np.sqrt(np.mean((fit.predict(xd)-f(xd,name))**2))),'mlp_observed_rmse':float(np.sqrt(np.mean((fit.predict(xt)-f(xt,name))**2))),'ess_n':float(w.sum()**2/(n*(w@w))),'residual_sd':fit.residual_sd}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 name=FUNCS[a.index//20];rho=(0.,.9)[(a.index%20)//10];seed=41000+a.index%10;t=time.monotonic();row=run(name,rho,seed);row['index']=a.index;row['seconds']=time.monotonic()-t
 row['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),root/'legacy/rw_ei/reweighted_ei_experiment.py',root/'legacy/rw_ei/transport_map_density.py']};a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2,allow_nan=False));os.replace(tmp,a.out);print(json.dumps({'index':a.index,'seconds':row['seconds'],'estimates':row['estimates']}),flush=True)
if __name__=='__main__':main()
