"""Fixed-pair sensitivity to extra history and global signal regression, B subjects only."""
import json
from rest import DATA, COHORT, HERE, ASSET, N, geometry, sha, stats, signal, np, io

z=np.load(HERE/'model.npz')
group,W=geometry()
assert np.array_equal(group,z['group'])
peak=np.array(json.loads((HERE/'diagnosis.json').read_text())['peak_train_pair_1based'])-1
a=np.load(ASSET)
v=a['volume7']
def center(k):
    inside=v>0; idx=np.where(inside)
    xyz=np.column_stack(idx)[group[v[idx]-1]==k]
    return (a['affine']@np.r_[xyz.mean(0),1])[:3]
print('pair centroids',list(map(center,peak)))
# Fit the two target equations individually to each person's complete set of inputs.
arr={}
fields=['Schaefer1000_'+v for v in ('NoGSR','GSR')]
for r in json.loads(COHORT.read_text())['records']:
    if r['group']!='B':continue
    data=io.loadmat(DATA/(r['subject']+'.mat'),variable_names=fields)
    for name in fields:
        x=data[name]
        if x.shape!=(1200,1000):continue
        assert sha(x)==r['array_sha256'][name.split('_')[-1]]
        ts=signal.detrend((W.T@x.T).T,axis=0)
        ts/=ts.std(0)
        for lag in (1,2):
            src=np.column_stack([ts[lag-i:-i] for i in range(1,lag+1)])
            y=ts[lag:,peak]
            src-=src.mean(0);y-=y.mean(0)
            e=y-src@np.linalg.lstsq(src,y,rcond=None)[0]
            arr.setdefault(name+'_'+str(lag),[]).append(float(np.corrcoef(e.T)[0,1]))
assert all(len(x)==526 for x in arr.values())
assert np.allclose(arr[fields[0]+'_1'],z['partial'],atol=1e-10,rtol=0)
out={k:{'n':len(x),'positive':int((np.array(x)>0).sum()),**stats(x)} for k,x in arr.items()}
out['centroids_mm']=[center(k).tolist() for k in peak]
(HERE/'pair.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
