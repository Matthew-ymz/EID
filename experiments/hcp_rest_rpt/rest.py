"""Single-step HCP REST1_LR pilot. Local input only, no task fields or Yeo labels used."""
from pathlib import Path
import json, hashlib, time
import numpy as np
from scipy import io, signal, sparse
from sklearn.cluster import AgglomerativeClustering

HERE=Path(__file__).resolve().parent
EID=HERE.parents[1]
YEO=HERE.parent/'yeo_recovery'
ASSET=YEO/'assets/atlas_mapping.npz'
COHORT=YEO/'results/full_20261029/cohort.json'
DATA=EID.parent/'EISyn/data/hcp_s1200_rest1_task_lr_schaefer500_1000_timeseries'
SEED=20261222
N=100
def geometry():
    # Surface adjacency on the inflated mesh, never network membership.
    a=np.load(ASSET)
    groups=[]
    for hi,h in enumerate(['lh','rh']):
        ids=a[h+'_roi']; f=a[h+'_faces']; v=a[h+'_coords']
        e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
        e=ids[e]; e=e[(e.min(1)>=0)&(e[:,0]!=e[:,1])]-500*hi
        conn=sparse.csr_matrix((np.ones(len(e)),e.T),shape=(500,500))
        conn=conn+conn.T
        assert sparse.csgraph.connected_components(conn)[0]==1
        xyz=np.array([v[ids==i+500*hi].mean(0) for i in range(500)])
        partition=AgglomerativeClustering(n_clusters=N//2,linkage='ward',connectivity=conn).fit_predict(xyz)
        groups.extend(np.where(partition==i)[0]+500*hi for i in range(N//2))
    group=np.zeros(1000,dtype=int)
    for j,k in enumerate(np.random.default_rng(SEED).permutation(N)):
        group[groups[k]]=j
    w=a['voxel_counts'].astype(float)
    W=sparse.csr_matrix((w/np.bincount(group,w)[group],(np.arange(1000),group)),shape=(1000,N))
    assert np.allclose(W.sum(0),1) and np.all(np.bincount(group)>0)
    return group,W

def sha(x):
    h=hashlib.sha256()
    for v in (str(x.dtype).encode(),str(x.shape).encode(),np.ascontiguousarray(x).tobytes()):h.update(v)
    return h.hexdigest()

def moments(x,y):
    x=x-x.mean(0); y=y-y.mean(0)
    return np.stack([x.T@x,y.T@x,y.T@y])/len(x)

def fit(m):
    xx,yx,yy=m
    a=np.linalg.solve(xx,yx.T).T
    return a,resid(m,a)

def resid(m,a):
    xx,yx,yy=m
    d=yy-a@yx.T-yx@a.T+a@xx@a.T
    return (d+d.T)*.5

def corr(d):
    sd=np.sqrt(np.diag(d))
    return d/np.outer(sd,sd)

def diag(d):
    return np.diag(np.diag(d))

def half(d):
    return np.log2(np.diag(np.linalg.cholesky(d))).sum()

def gain(m,d):
    # Mean per-frame log2 likelihood difference, joint vs diagonal, held-out scatter m.
    diff=np.linalg.inv(d)-np.diag(1/np.diag(d))
    return half(diag(d))-half(d)-np.sum(m*diff)/(2*np.log(2))

def stats(x):
    return dict(zip(['min','q25','median','q75','max'],np.quantile(x,[0,.25,.5,.75,1]).tolist()))

def run():
    start=time.time()
    group,W=geometry()
    print('leaf constituents',stats(np.bincount(group)),flush=True)
    records=json.loads(COHORT.read_text())['records']
    assert len(set(r['subject'] for r in records))==len(records)==1058
    A=[]; B=[]; excluded=[]
    for i,r in enumerate(records):
        field='Schaefer1000_NoGSR'
        x=io.loadmat(DATA/(r['subject']+'.mat'),variable_names=[field])[field]
        if x.shape!=(1200,1000):
            excluded.append(x.shape[0]);continue
        assert np.isfinite(x).all() and sha(x)==r['array_sha256']['NoGSR']
        z=signal.detrend((W.T@x.T).T,axis=0)
        assert np.all(z.std(0)>0)
        z/=z.std(0)
        m=moments(z[:-1],z[1:])
        (A if r['group']=='A' else B).append(m)
        if i%200==0:print(i,round(time.time()-start,1),flush=True)
    assert (len(A),len(B),len(excluded))==(528,526,4)
    A=np.array(A); B=np.array(B)
    train=A.mean(0); a,d=fit(train)
    test=B.mean(0); t=resid(test,a)
    uni=np.diag(np.diag(train[1])/np.diag(train[0]))
    tr=np.triu_indices(N,1)
    peak=np.argmax(np.abs(corr(d)[tr]))
    pair=tuple(int(k[peak]) for k in tr)
    gains=[]; absrs=[]; pairrs=[]; partial=[]; partial_mean=np.zeros_like(d)
    for b in B:
        rb=resid(b,a); cr=corr(rb)
        gains.append(gain(rb,d))
        absrs.append(np.median(np.abs(cr[tr])))
        pairrs.append(cr[pair])
        # Partial corr. of the two future signals controlling all current ROIs within person.
        individual=corr(fit(b)[1])
        partial_mean+=individual/len(B)
        partial.append(individual[pair])
    out=dict(n_train=len(A),n_test=len(B),excluded_frames=excluded,N=N,tr_s=.72,
        data_sha256=hashlib.sha256(COHORT.read_bytes()).hexdigest(),
        asset_sha256=hashlib.sha256(ASSET.read_bytes()).hexdigest(),
        train_condition_number=float(np.linalg.cond(train[0])),
        joint_gain_bits_per_frame=stats(gains),n_gain_positive=int(np.sum(np.array(gains)>0)),
        mean_gain_bits_per_frame=float(np.mean(gains)),mean_abs_corr_train=float(np.abs(corr(d)[tr]).mean()),
        mean_abs_corr_test=float(np.abs(corr(t)[tr]).mean()),median_pair_abs_r_by_subject=stats(absrs),
        pooled_test_abs_corr=stats(np.abs(corr(t)[tr])),
        residual_pattern_agreement=float(np.corrcoef(corr(d)[tr],corr(t)[tr])[0,1]),
        peak_train_pair_1based=[k+1 for k in pair],peak_train_r=float(corr(d)[pair]),
        fixed_test_r=float(corr(t)[pair]),fixed_pair_subject_r=stats(pairrs),
        fixed_pair_individual_partial=stats(partial),
        partial_same_sign=int(np.sum(np.sign(partial)==np.sign(corr(d)[pair]))),
        test_ar_error=float(np.trace(resid(test,uni))/N),test_var_error=float(np.trace(t)/N),
        test_null_error=float(np.trace(test[2])/N))
    assert np.isclose(gain(t,d),np.mean(gains))
    print(json.dumps(out,indent=2),flush=True)
    (HERE/'diagnosis.json').write_text(json.dumps(out,indent=2)+'\n')
    # Only group-level channel and bootstrap parameters kept.
    rng=np.random.default_rng(SEED)
    idx=rng.integers(0,len(A),(32,len(A)))
    reps=[fit(A[ix].mean(0)) for ix in idx]
    precs=np.array([np.linalg.inv(w@w.T+diag(r)) for w,r in reps])
    np.savez_compressed(HERE/'model.npz',group=group,a=a,d=d,t=t,partial_mean=partial_mean,
                        boot=precs,gains=gains,partial=partial)
    print('seconds',time.time()-start)
if __name__=='__main__':run()
