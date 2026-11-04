"""Frozen paired RW-EI factorial benchmark. One Slurm task = one independent seed."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, math, os, platform, sys, time
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree
from scipy.special import ndtr
sys.path.insert(0, str(Path(__file__).resolve().parent / 'legacy'))
from rw_ei import reweighted_ei_experiment as old
from rw_ei.transport_map_density import fit_polynomial_triangular_transport_map_density

SIZES=(1000,8000,32000)
RHOS=(0.,0.5,0.9)
DEV=tuple(range(10000,10030))
CONFIRM=tuple(range(20000,20030))
NEW=tuple(range(30000,30030))

def mechanism(x, which):
    if which == 'original': return old.known_dynamics(x)
    a,b=x[:,0],x[:,1]
    return .6*a+.5*b+.8*np.sin(np.pi*a)+.7*(b*b-1/3)+.6*a*b

def quadrature(which, n=96, ny=3000, tail=8.):
    x,w=leggauss(n); a,b=np.meshgrid(x,x,indexing='ij'); mu=mechanism(np.column_stack([a.ravel(),b.ravel()]),which)
    weights=np.outer(w,w).ravel()/4
    y=np.linspace(mu.min()-tail*.3,mu.max()+tail*.3,ny); p=np.empty(ny)
    for start in range(0,ny,128):
        z=(y[start:start+128,None]-mu[None,:])/.3
        p[start:start+128]=(np.exp(-.5*z*z)@weights)/(.3*np.sqrt(2*np.pi))
    mass=np.trapz(p,y); p/=mass
    return float(-np.trapz(p*np.log2(np.maximum(p,1e-300)),y)-.5*np.log2(2*np.pi*np.e*.3**2))

def samples(n,rho,seed,which):
    rng=np.random.default_rng(seed); z=rng.multivariate_normal([0.,0.],[[1.,rho],[rho,1.]],size=n)
    x=2*ndtr(z)-1
    return x,(mechanism(x,which)+.3*rng.normal(size=n)).reshape(-1,1)

def diagnostics(w,x):
    w=np.asarray(w); w=w/w.sum(); mean=w@x
    var=w@((x-mean)**2)
    cov=w@((x[:,0]-mean[0])*(x[:,1]-mean[1]))
    # Difference of weighted first/second moments from the specified uniform target.
    return {'ess':float(1/(w@w)),'ess_ratio':float(1/(w@w)/len(w)),
            'max_weight':float(w.max()),'weighted_source_corr':float(cov/np.sqrt(var[0]*var[1])),
            'target_moment_error':float(np.linalg.norm(np.r_[mean,var-1/3]))}

def crossfit(x,y,seed,k=20):
    rng=np.random.default_rng(seed+82001); ids=rng.permutation(len(x)); folds=np.array_split(ids,2); vals=[]
    for ti,vi in [(folds[0],folds[1]),(folds[1],folds[0])]:
        train=x[ti]; test=x[vi]; yr=y[ti]; yv=y[vi]
        ref=np.column_stack([train[rng.permutation(len(train)),j] for j in range(x.shape[1])])+rng.normal(scale=1e-10,size=train.shape)
        pt=cKDTree(train); qt=cKDTree(ref)
        def weights(z,insample):
            dp=pt.query(z,k=k+1 if insample else k)[0][:,-1]; dq=qt.query(z,k=k)[0][:,-1]
            scale=(len(train)-1)/len(ref) if insample else len(train)/len(ref)
            return np.exp(np.clip(x.shape[1]*(np.log(np.maximum(dp,1e-12))-np.log(np.maximum(dq,1e-12)))+np.log(scale),-20,20))
        wt=weights(train,True); wv=weights(test,False); wv=wv/wv.sum()
        joint=fit_polynomial_triangular_transport_map_density(np.c_[train,yr],degree=5,sample_weight=wt)
        source=fit_polynomial_triangular_transport_map_density(train,degree=5,sample_weight=wt)
        target=fit_polynomial_triangular_transport_map_density(yr,degree=5,sample_weight=wt)
        point=(joint.log_prob(np.c_[test,yv])-source.log_prob(test)-target.log_prob(yv))/np.log(2)
        vals.append(float(wv@point))
    return float(np.mean(vals))

def select_mlp(x,y,seed):
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed+30013); order=rng.permutation(len(x)); c=max(32,round(.2*len(x)))
    cal=order[:c]; rest=order[c:]; split=round(.75*len(rest)); train=rest[:split]; valid=rest[split:]
    xm=x[train].mean(0); xs=x[train].std(0); xs=np.where(xs>1e-8,xs,1)
    ym=float(y[train].mean()); ys=max(float(y[train].std()),1e-8)
    xt=torch.tensor((x[train]-xm)/xs,dtype=torch.float32); yt=torch.tensor((y[train]-ym)/ys,dtype=torch.float32)
    xv=torch.tensor((x[valid]-xm)/xs,dtype=torch.float32); yv=y[valid].reshape(-1)
    best=None
    for cand,(width,epochs) in enumerate(((32,120),(64,120),(32,240))):
        torch.manual_seed(seed+90001+cand)
        net=torch.nn.Sequential(torch.nn.Linear(2,width),torch.nn.Tanh(),torch.nn.Linear(width,width),torch.nn.Tanh(),torch.nn.Linear(width,1))
        optim=torch.optim.Adam(net.parameters(),lr=.01,weight_decay=1e-4)
        gen=torch.Generator().manual_seed(seed+91001+cand)
        for _ in range(epochs):
            for batch in torch.randperm(len(xt),generator=gen).split(256):
                optim.zero_grad(set_to_none=True); loss=((net(xt[batch])-yt[batch])**2).mean(); loss.backward(); optim.step()
        with torch.no_grad(): pred=net(xv).numpy().ravel()*ys+ym
        score=float(np.mean((pred-yv)**2))
        if best is None or score<best[0]:best=(score,width,epochs,net)
    score,width,epochs,net=best
    def predict(xx):
        with torch.no_grad():return net(torch.tensor((xx-xm)/xs,dtype=torch.float32)).numpy().ravel()*ys+ym
    sd=float(np.std(y[cal,0]-predict(x[cal]),ddof=1))
    return predict,max(sd,1e-8),{'width':width,'epochs':epochs,'validation_mse':score,'noise_sd':sd,'n_train':len(train),'n_validation':len(valid),'n_calibration':len(cal)}

def select_polynomial(x,y,seed):
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import Ridge
    rng=np.random.default_rng(seed+30013); order=rng.permutation(len(x)); c=max(32,round(.2*len(x)))
    cal=order[:c]; rest=order[c:]; split=round(.75*len(rest)); train=rest[:split]; valid=rest[split:]
    best=None
    for degree in (3,5,7):
        poly=PolynomialFeatures(degree=degree,include_bias=False); a=poly.fit_transform(x[train]); b=poly.transform(x[valid])
        for alpha in (1e-4,1e-2,1.):
            model=Ridge(alpha=alpha).fit(a,y[train,0]); score=float(np.mean((model.predict(b)-y[valid,0])**2))
            if best is None or score<best[0]:best=(score,degree,alpha,poly,model)
    score,degree,alpha,poly,model=best
    def predict(xx):return model.predict(poly.transform(xx))
    sd=float(np.std(y[cal,0]-predict(x[cal]),ddof=1))
    return predict,max(sd,1e-8),{'degree':degree,'alpha':alpha,'validation_mse':score,'noise_sd':sd,'n_train':len(train),'n_validation':len(valid),'n_calibration':len(cal)}

def task(index):
    if not 0<=index<900:raise ValueError(index)
    group=index//270
    if group<3:
        row=index%270;n=SIZES[row//90];rho=RHOS[(row%90)//30];i=row%30
        return [('dev','original',DEV[i]),('confirm','original',CONFIRM[i]),('transfer','new',NEW[i])][group]+(n,rho)
    row=index-810
    return ('reproduce','original',row%30,8000,RHOS[row//30])

def run(index,truth):
    role,which,seed,n,rho=task(index);cfg=old.ExperimentConfig(n_samples=n,rho=rho,seeds=(seed,),intervention_samples=n,mlp_epochs=120,oracle_nodes=96,oracle_y_points=3000)
    if role in ('confirm','reproduce'):
        import torch
        torch.set_num_threads(1)
        with torch.no_grad(): torch.nn.Linear(2,2)(torch.zeros((8,2)))
    if role=='confirm':
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import PolynomialFeatures
    t0=time.monotonic();x,y=samples(n,rho,seed,which); rng=np.random.default_rng(seed+10009);xd=rng.uniform(-1,1,(n,2)); eps=np.random.default_rng(seed+20011).normal(size=n)
    yd=(mechanism(xd,which)+.3*eps).reshape(-1,1)
    weight_start=time.monotonic();w=old.estimate_product_density_ratio_knn(x,k=20,seed=seed)
    weight_seconds=time.monotonic()-weight_start
    wt=old.gaussian_copula_true_weights(x,rho=rho)
    estimates={};d={};timings={'rw_weight':weight_seconds}
    def add(name,xx,yy,weight=None):
        start=time.monotonic(); estimates[name]=float(old._tm_ei(xx,yy,degree=5,sample_weight=weight)['mi_hat']);timings[name]=time.monotonic()-start
    for name,weight in [('rw',w),('equal',np.ones(n)),('clipped50',np.minimum(w,np.quantile(w,.5)))]:
        add(name,x,y,weight);d[name]=diagnostics(weight,x)
    if role in ('confirm','reproduce'):
        add('observed',x,y);add('oracle_tm',xd,yd);add('true_weight',x,y,wt)
        start=time.monotonic();fit=old._fit_mlp(x,y,cfg,seed=seed); pred=fit.predict(xd);timings['original_mlp_fit']=time.monotonic()-start
        add('mlp_original',xd,(pred+fit.residual_sd*eps).reshape(-1,1));add('mlp_known_noise',xd,(pred+.3*eps).reshape(-1,1))
        if role=='confirm':
            start=time.monotonic();predict,sd,meta=select_mlp(x,y,seed);timings['selected_mlp_fit']=time.monotonic()-start;d['selected_mlp']=meta
            add('mlp_selected',xd,(predict(xd)+sd*eps).reshape(-1,1))
            start=time.monotonic();predict,sd,meta=select_polynomial(x,y,seed);timings['selected_poly_fit']=time.monotonic()-start;d['selected_poly']=meta
            add('poly_selected',xd,(predict(xd)+sd*eps).reshape(-1,1))
            start=time.monotonic();estimates['rw_crossfit']=crossfit(x,y,seed);timings['rw_crossfit']=time.monotonic()-start
    if not all(np.isfinite(v) for v in estimates.values()):raise ValueError('non-finite estimate')
    return {'task':index,'role':role,'mechanism':which,'seed':seed,'n':n,'rho':rho,'unit':'bits','truth':truth[which],
            'estimates':estimates,'diagnostics':d,'timings_seconds':timings,'elapsed_seconds':time.monotonic()-t0,
            'software':{'python':platform.python_version(), **{package:importlib.metadata.version(package) for package in ('numpy','scipy','pandas','torch','scikit-learn')}},
            'source_sha256':{str(p.relative_to(Path(__file__).resolve().parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),Path(__file__).resolve().parent/'legacy/rw_ei/reweighted_ei_experiment.py',Path(__file__).resolve().parent/'legacy/rw_ei/transport_map_density.py')}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int);p.add_argument('--output',type=Path,required=True);p.add_argument('--truth',type=Path,required=True);p.add_argument('--write-truth',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.write_truth:
        obj={m:quadrature(m) for m in ('original','new')}; obj['verification_144_6000_10sigma']={m:quadrature(m,144,6000,10.) for m in ('original','new')}
        a.truth.write_text(json.dumps(obj,indent=2));print(obj);return
    truth=json.loads(a.truth.read_text());row=run(a.task,truth)
    a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2,allow_nan=False));os.replace(tmp,a.output);print(json.dumps(row),flush=True)
if __name__=='__main__':main()
