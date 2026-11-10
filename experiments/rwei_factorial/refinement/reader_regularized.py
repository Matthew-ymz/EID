"""Exploratory scalar monotone density maps and response regression for EI.

Each one-dimensional density induces T(y)=Phi^{-1}(F(y)); KDE supplies F.
Conditional model assumes a flexible mean and a source-independent residual law.
This is an experimental conditional map, not a general heteroscedastic flow.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
from sklearn.linear_model import Ridge


def features(x):
    """Fixed tensor cubic B-spline basis on the known intervention support."""
    x=np.asarray(x)
    spl=SplineTransformer(n_knots=9,degree=3,knots=np.linspace(-1,1,9)[:,None],extrapolation='constant',include_bias=True)
    a=spl.fit_transform(x[:,0,None]); b=spl.fit_transform(x[:,1,None])
    return np.einsum('ni,nj->nij',a,b).reshape(len(x),-1)


def fit_mean(x,y,w,alpha=0.001):
    w=np.asarray(w,dtype=float);w=w/w.mean()
    m=Ridge(alpha=alpha,fit_intercept=True).fit(features(x),np.asarray(y).ravel(),sample_weight=w)
    return m

class SmoothDensity:
    """A mixture of Gaussian kernels, yielding a differentiable monotone CDF map."""
    def __init__(self,values,weights,grid_size=4097):
        from scipy.ndimage import gaussian_filter1d
        v=np.asarray(values).ravel();w=np.asarray(weights,dtype=float).ravel();w=w/w.sum()
        self.ess=1/np.sum(w*w);mu=w@v;sd=np.sqrt(w@((v-mu)**2))
        self.bandwidth=max(1e-3,1.06*sd*self.ess**(-.2))
        lo=float(v.min()-8*self.bandwidth);hi=float(v.max()+8*self.bandwidth)
        self.edges=np.linspace(lo,hi,grid_size+1);self.grid=(self.edges[1:]+self.edges[:-1])/2;dx=self.grid[1]-self.grid[0]
        hist=np.histogram(v,bins=self.edges,weights=w)[0]
        self.pdf=gaussian_filter1d(hist,self.bandwidth/dx,mode='constant',truncate=6)/dx
        self.pdf=np.maximum(self.pdf,1e-300)
        self.pdf/=np.trapz(self.pdf,self.grid)
    def log_prob(self,v):
        # Tail extrapolation: normal kernel tails centered at boundary grid point.
        v=np.asarray(v).ravel();clipped=np.clip(v,self.grid[0],self.grid[-1]);lv=np.log(np.interp(clipped,self.grid,self.pdf))
        return lv-.5*((v-clipped)/self.bandwidth)**2

class Reader:
    def __init__(self,x,y,w):
        y=np.asarray(y).ravel();self.mean=fit_mean(x,y,np.ones(len(x)),alpha=0.1);self.marginal=SmoothDensity(y,w)
        self.residual=SmoothDensity(y-self.mean.predict(features(x)),w)
    def information_density(self,x,y):
        y=np.asarray(y).ravel();return (self.residual.log_prob(y-self.mean.predict(features(x)))-self.marginal.log_prob(y))/np.log(2)


def estimate(x,y,w,seed,assisted=False,n_target=None):
    """Fit density on half, evaluate on held-out half; optional residual correction."""
    n=len(x);rng=np.random.default_rng(seed+41791);order=rng.permutation(n);split=n//2;tr,ev=order[:split],order[split:]
    model=Reader(x[tr],y[tr],w[tr]);g=model.information_density(x[ev],y[ev]);we=np.asarray(w[ev]);we=we/we.sum()
    raw=float(we@g);result={'ei_bits':raw,'density_train':len(tr),'density_eval':len(ev),'marginal_bandwidth':model.marginal.bandwidth,'residual_bandwidth':model.residual.bandwidth}
    if assisted:
        # Held-out score is split again so the correction is evaluated on data
        # not used to fit the regression of the score on X.
        pieces=np.array_split(np.arange(len(ev)),2);target=rng.uniform(-1,1,(n_target or n,2));ft=features(target);vals=[]
        for train,test in ((pieces[0],pieces[1]),(pieces[1],pieces[0])):
            regression=fit_mean(x[ev][train],g[train],np.ones(len(train)),alpha=.1)
            pred=regression.predict(features(x[ev][test]));wt=we[test];wt=wt/wt.sum()
            vals.append(float(regression.predict(ft).mean()+wt@(g[test]-pred)))
        result['assisted_bits']=float(np.mean(vals));result['assisted_note']='experimental score-regression correction; no double-robustness claim'
    if not all(np.isfinite(v) for v in (result['ei_bits'],result.get('assisted_bits',0))):raise ValueError('nonfinite estimate')
    return result
