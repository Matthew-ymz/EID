"""Plot all paired records; bootstrap pointwise MAE over seed."""
from pathlib import Path
import json, math
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
rows=[json.loads(p.read_text()) for p in sorted((here/'results_regularized').glob('task_*.json'))]
assert len(rows)==270 and sorted(r['task'] for r in rows)==list(range(270))
assert all(np.isfinite(r['truth_bits']) and all(np.isfinite(v) for q in r['reader_results'].values() for v in (q['ei_bits'],q['seconds'],q['ess_over_n'])) for r in rows)
assert len({json.dumps(r['algorithm_sha256'],sort_keys=True) for r in rows})==1
oracle=json.loads((here/'oracle_regularized.json').read_text())['records']; assert len(oracle)==90
methods=[('old_rw','Old RW','baseline','rw','#ba5269','o'),('mlp','MLP','baseline','mlp_original','#3379a6','s'),('knn','New reader + kNN','reader_results','knn','#dc8b33','^'),('copula','New reader + copula','reader_results','copula','#6b9f88','D'),('assisted','Copula + correction','reader_results','assisted','#784f94','v'),('known','New reader + known ratio','reader_results','known_ratio','#555555','P')]
def values(r,m):
 _,_,kind,key,_,_=m
 if kind=='baseline':return r[kind][key]
 if key=='assisted':return r[kind]['copula']['assisted_bits']
 return r[kind][key]['ei_bits']
def boot(v):
 v=np.asarray(v);rng=np.random.default_rng(12345);q=rng.choice(v,size=(2000,len(v)),replace=True).mean(axis=1);return [float(v.mean()),*map(float,np.quantile(q,[.025,.975]))]
summary={'unit':'bits','interpretation':'exploratory; pointwise 95% seed bootstrap for MAE; 30 paired seeds','oracle':[],'cells':[]}
for mech,sigma in [('original',.1),('original',.3),('new',.3)]:
 rr=[x for x in oracle if x['mechanism']==mech and x['sigma']==sigma]
 summary['oracle'].append({'mechanism':mech,'sigma':sigma, 'old':boot([abs(x['baseline_bits']-x['truth_bits']) for x in rr]),'new':boot([abs(x['new_bits']-x['truth_bits']) for x in rr])})
for n in (1000,8000,32000):
 for rho in (0.,.5,.9):
  rr=[r for r in rows if r['n']==n and r['rho']==rho]; assert sorted(r['seed'] for r in rr)==list(range(20000,20030))
  rec={'n':n,'rho':rho,'methods':{}}
  for m in methods:
   errors=np.array([values(r,m)-r['truth_bits'] for r in rr]);base=np.array([values(r,methods[1])-r['truth_bits'] for r in rr]);delta=np.abs(errors)-np.abs(base);h=float(t.ppf(.975,29)*delta.std(ddof=1)/np.sqrt(30))
   rec['methods'][m[0]]={'mae_ci95':boot(abs(errors)),'bias':float(errors.mean()),'paired_mae_difference_vs_mlp':[float(delta.mean()),float(delta.mean()-h),float(delta.mean()+h)],'max_abs_error':float(np.max(np.abs(errors)))}
  summary['cells'].append(rec)
(here/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
ax=axes[0,0];xs=np.arange(3)
for offset,key,label,col in [(-.16,'old','Old TM','#555555'),(.16,'new','New reader','#ba5269')]:
 vals=[o[key] for o in summary['oracle']];ax.errorbar(xs+offset,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],fmt='o',capsize=3,color=col,label=label)
ax.set(xticks=xs,xticklabels=['Original\nσ=0.1','Original\nσ=0.3','New\nσ=0.3'],ylabel='MAE (bits)',title='A  Oracle intervention, N=8k');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
for ax,n in zip(axes.flat[1:],(1000,8000,32000)):
 cells=[c for c in summary['cells'] if c['n']==n]
 for mid,label,_,_,color,marker in methods:
  v=[c['methods'][mid]['mae_ci95'] for c in cells]
  ax.errorbar([0,.5,.9],[z[0] for z in v],yerr=[[z[0]-z[1] for z in v],[z[2]-z[0] for z in v]],marker=marker,ms=4,capsize=2,color=color,label=label,linewidth=1.2)
 ax.set(yscale='log',xticks=[0,.5,.9],xlabel='Copula parameter ρ',ylabel='MAE (bits, log scale)',title=f'{"BCD"[(1000,8000,32000).index(n)]}  N={n:,}')
 ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
fig.savefig(here/'comparison.png',dpi=200);plt.close(fig)
print('validated',len(rows),'records,',len(oracle),'oracle rows')
