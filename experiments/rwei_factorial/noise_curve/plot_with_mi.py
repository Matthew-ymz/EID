"""Validate the completed factorial records, compute frozen comparisons, and render one figure."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.stats import t,ttest_1samp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import task

SIZES=(1000,8000,32000);RHOS=(0.,.5,.9);DENSE_SIZES=(1000,2000,4000,8000,16000,32000,64000);DENSE_RHOS=(0.,.15,.3,.5,.7,.8,.9);METHODS=('rw','mlp_original','mlp_selected','poly_selected','oracle_tm')
COLORS={'observed':'#8c6d9c','rw':'#bd5367','mlp_original':'#3c77a8','mlp_selected':'#679eae','poly_selected':'#ad8634','oracle_tm':'#555555'}
def interval(x):
    x=np.asarray(x,dtype=float); mean=float(x.mean());half=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return [mean,mean-half,mean+half]
def clustered_rate(rows, eligible, event):
    """Resample seed blocks, preserving paired N/rho conditions in each block."""
    chosen=[r for r in rows if eligible(r)];k=sum(bool(event(r)) for r in chosen);n=len(chosen)
    if n==0:return {'count':int(k),'denominator':0,'value':None,'ci95':None}
    seeds=sorted({r['seed'] for r in rows}); group={seed:[r for r in rows if r['seed']==seed] for seed in seeds}
    rng=np.random.default_rng(20261104);boot=[]
    for sample in rng.choice(seeds,size=(2000,len(seeds)),replace=True):
        den=sum(sum(bool(eligible(r)) for r in group[s]) for s in sample)
        if den:
            num=sum(sum(bool(eligible(r) and event(r)) for r in group[s]) for s in sample)
            boot.append(num/den)
    lo,hi=np.quantile(boot,[.025,.975])
    return {'count':int(k),'denominator':int(n),'value':k/n,'ci95':[float(lo),float(hi)],'ci_method':'95% seed-block percentile bootstrap, 2000 replicates'}
def err(r,m):return abs(r['estimates'][m]-r['truth'])
def summarize(rows,legacy):
    dev=[r for r in rows if r['role']=='dev']; confirm=[r for r in rows if r['role']=='confirm']; transfer=[r for r in rows if r['role']=='transfer'];repro=[r for r in rows if r['role']=='reproduce']
    if tuple(map(len,(dev,confirm,transfer,repro)))!=(270,270,270,90):raise ValueError('incomplete roles')
    cuts=(0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9);choices=[]
    for c in cuts:
        accepted=[r for r in dev if r['diagnostics']['rw']['ess_ratio']>=c];bad=sum(err(r,'rw')>.05 for r in accepted)
        if len(accepted)>=10 and bad/len(accepted)<=.1:choices.append((len(accepted),-c,c))
    threshold=max(choices)[2] if choices else None
    def gate(group,method):
        if threshold is None:return None
        accept=lambda r:r['diagnostics'][method]['ess_ratio']>=threshold
        bad=lambda r:err(r,method)>.05
        return {'coverage':clustered_rate(group,lambda r:True,accept),
                'false_accept_among_accepted':clustered_rate(group,accept,bad),
                'false_accept_among_inaccurate':clustered_rate(group,bad,accept),
                'false_reject_among_accurate':clustered_rate(group,lambda r:not bad(r),lambda r:not accept(r))}
    gates={name:{m:gate(group,m) for m in ('rw','equal','clipped50')} for name,group in [('development',dev),('confirm',confirm),('new_mechanism',transfer)]}
    cells=[]
    for n in SIZES:
        for rho in RHOS:
            rr=sorted([r for r in confirm if r['n']==n and r['rho']==rho],key=lambda x:x['seed'])
            d=np.array([err(r,'rw')-err(r,'mlp_original') for r in rr]);p=float(ttest_1samp(d,0).pvalue)
            cells.append({'n':n,'rho':rho,'replicates':len(rr),'mae':{m:interval([err(r,m) for r in rr]) for m in METHODS},
                          'delta_rw_minus_original_abs_error':interval(d),'p':p,'bias':{m:interval([r['estimates'][m]-r['truth'] for r in rr]) for m in METHODS},
                          'mean_ess_ratio':float(np.mean([r['diagnostics']['rw']['ess_ratio'] for r in rr]))})
    order=sorted(range(9),key=lambda i:cells[i]['p']);running=0.
    for j,i in enumerate(order):
        running=max(running,min(1.,(9-j)*cells[i]['p']));cells[i]['holm_p']=running
    by={(r['n'],r['rho'],r['seed']):r for r in confirm};seeds=sorted({r['seed'] for r in confirm})
    def delta(n,rho,seed):
        r=by[n,rho,seed];return err(r,'rw')-err(r,'mlp_original')
    interaction=[(delta(32000,.9,s)-delta(1000,.9,s))-(delta(32000,0.,s)-delta(1000,0.,s)) for s in seeds]
    old={(r['n_samples'],r['rho'],r['seed'],r['method']):r for r in legacy['records']};mapping={'rw':'reweight_knn_tm','observed':'observational_tm','oracle_tm':'oracle_tm','mlp_original':'mlp_tm','true_weight':'reweight_true_tm'}
    reproduction=[]
    for r in repro:
        for new,former in mapping.items():
            previous=old[(r['n'],r['rho'],r['seed'],former)]['ei_bits'];actual=r['estimates'][new]
            reproduction.append({'n':r['n'],'rho':r['rho'],'seed':r['seed'],'method':new,'old':previous,'new':actual,'difference':actual-previous})
    return {'unit':'bits','tolerance_bits':.05,'threshold':threshold,'gate':gates,'cells':cells,'exploratory_interaction':interval(interaction),
            'reproduction':{'count':len(reproduction),'max_abs_difference':max(abs(r['difference']) for r in reproduction),'rows':reproduction}}

def summarize_mi(rows):
    levels=[]
    for rho in DENSE_RHOS:
        rr=[r for r in rows if r['role'] in ('confirm','densify') and r['n']==8000 and r['rho']==rho]
        if sorted(r['seed'] for r in rr)!=list(range(20000,20030)):
            raise ValueError(f'missing or duplicate paired seeds for rho={rho}')
        if any(abs(r['truth']-1.547378822280678)>1e-12 for r in rr):
            raise ValueError('inconsistent fixed EI truth')
        if any(not math.isfinite(r['estimates'][m]) for r in rr for m in ('observed','rw','mlp_original')):
            raise ValueError('nonfinite estimate')
        levels.append({'rho':rho,'n':8000,'replicates':len(rr),'ei_truth_bits':rr[0]['truth'],
                       'estimates':{m:interval([r['estimates'][m] for r in rr]) for m in ('observed','rw','mlp_original')}})
    return {'unit':'bits','noise_sigma':0.3,'levels':levels,'uncertainty':'95% pointwise t interval over 30 paired seeds',
            'rho_definition':'Gaussian copula parameter, not Pearson correlation of uniform sources',
            'scope':'rho=0,0.5,0.9 confirmatory grid; other rho values exploratory'}

def plot(rows,summary,dest,noise,mi):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(18,16),constrained_layout=True);grid=fig.add_gridspec(4,3)
    a=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[0,2]),
       fig.add_subplot(grid[1,0]),None,fig.add_subplot(grid[1,1]),
       fig.add_subplot(grid[2,0]),fig.add_subplot(grid[2,1]),fig.add_subplot(grid[2,2]),
       fig.add_subplot(grid[3,:])]
    mi_ax=fig.add_subplot(grid[1,2])
    confirm=[r for r in rows if r['role'] in ('confirm','densify')];transfer=[r for r in rows if r['role']=='transfer'];cells=summary['cells']
    def cell(n,rho):return next(c for c in cells if c['n']==n and c['rho']==rho)
    # a: sample-size slice of the new factorial data
    for m in ('rw','mlp_original','oracle_tm'):
        vals=[cell(n,.5)['mae'][m] for n in DENSE_SIZES];a[0].errorbar(DENSE_SIZES,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker='o',capsize=2,label=m,color=COLORS[m])
    a[0].set(xscale='log',xlabel='Observation pairs, N',ylabel='Absolute error (bits)',title='A  Sample size (ρ = 0.5)');a[0].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for n,marker in zip(SIZES,('o','s','^')):
        vals=[cell(n,rho)['mae']['rw'] for rho in DENSE_RHOS];a[1].errorbar(DENSE_RHOS,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker=marker,capsize=2,label=f'N={n:,}')
    a[1].set(xlabel='Copula parameter ρ',ylabel='RW absolute error (bits)',title='B  RW error across ρ');a[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    # c paired contrasts
    for n,marker in zip(SIZES,('o','s','^')):
        vals=[cell(n,rho)['delta_rw_minus_original_abs_error'] for rho in DENSE_RHOS]
        a[2].errorbar(DENSE_RHOS,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker=marker,capsize=2,label=f'N={n:,}')
    a[2].axhline(0,color='0.45',ls='--',lw=.7);a[2].set(xlabel='Copula parameter ρ',ylabel='RW − MLP error (bits)',title='C  Paired accuracy contrast');a[2].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for rho,c in zip(RHOS,('#4575a7','#d99d35','#c7515e')):
        rr=[r for r in confirm if r['rho']==rho];a[3].scatter([r['diagnostics']['rw']['ess_ratio'] for r in rr],[err(r,'rw') for r in rr],s=9,alpha=.45,color=c,label=f'ρ={rho:g}')
    a[3].axhline(.05,color='0.3',ls='--',lw=.8);threshold=summary['threshold']
    if threshold is not None:a[3].axvline(threshold,color='0.3',ls=':',lw=.8)
    a[3].set(xlabel='Estimated ESS/N',ylabel='RW absolute error (bits)',title='D  Expanded diagnostic (exploratory)');a[3].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for method,label,marker in [('rw','RW-EI','o'),('mlp_original','MLP fixed','s'),('mlp_selected','MLP selected','^'),('oracle_tm','Oracle TM','D')]:
        vals=[row['mae'][method] for row in noise['levels']];sigmas=[row['sigma'] for row in noise['levels']]
        a[5].errorbar(sigmas,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker=marker,ms=3,capsize=2,label=label,color=COLORS[method])
    a[5].set(xlabel='Noise standard deviation σ',ylabel='EI absolute error (bits)',title='F  Noise sensitivity (N=8k, ρ=0.5)')
    a[5].set_xticks([.1,.2,.3,.4,.6,.8,1.0],labels=['.1','.2','.3','.4','.6','.8','1'])
    a[5].tick_params(axis='x',labelsize=7)
    a[5].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for method,label,marker in [('observed','Observed MI (TM)','s'),('rw','RW-EI','o'),('mlp_original','MLP-EI','D')]:
        vals=[row['estimates'][method] for row in mi['levels']]
        mi_ax.errorbar(DENSE_RHOS,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker=marker,ms=3,capsize=2,label=label,color=COLORS[method])
    mi_ax.axhline(mi['levels'][0]['ei_truth_bits'],color='black',ls='--',lw=.8,label='EI truth')
    mi_ax.set(xlabel='Copula parameter ρ',ylabel='Information (bits)',title='K  Observed MI and EI (N=8k)')
    mi_ax.set_xticks(DENSE_RHOS,labels=['0','.15','.3','.5','.7','.8','.9'])
    mi_ax.tick_params(axis='x',labelsize=7)
    mi_ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    values=[];labs=[]
    for population in ('confirm','new_mechanism'):
        for method in ('rw','equal','clipped50'):
            rec=summary['gate'][population][method];v=None if rec is None else rec['false_accept_among_accepted'];values.append(v);labs.append(population+'\n'+method)
    for i,v in enumerate(values):
        if v is not None and v['value'] is not None:
            z=v['value'];lo,hi=v['ci95'];a[6].errorbar(i,z,yerr=[[max(0,z-lo)],[max(0,hi-z)]],fmt='o',capsize=3,color='#bd5367');a[6].annotate(f"{v['count']}/{v['denominator']}",(i,z),xytext=(0,6+(i%3)*9 if z>.95 else 6),textcoords='offset points',ha='center',fontsize=7)
    a[6].set(xticks=range(6),xticklabels=['Orig.\nRW','Orig.\nEqual','Orig.\nClipped','New\nRW','New\nEqual','New\nClipped'],ylim=(-.03,1.22),ylabel='Inaccurate among accepted',title='G  Frozen ESS rule: false acceptance');a[6].tick_params(axis='x',labelsize=7)
    if threshold is None:a[6].text(.5,.5,'No qualifying threshold',transform=a[6].transAxes,ha='center')
    for i,population in enumerate(('confirm','new_mechanism')):
        for j,m in enumerate(('rw','equal','clipped50')):
            v=summary['gate'][population][m]
            if v is not None:a[7].bar(i*4+j,v['coverage']['value'],color=('#bd5367','#999999','#dca75a')[j]);a[7].text(i*4+j,v['coverage']['value']+.02+j*.035,f"{v['coverage']['count']}/{v['coverage']['denominator']}",ha='center',fontsize=7)
    a[7].set(xticks=(1,5),xticklabels=('Original\nnew seeds','New\nmechanism'),ylim=(0,1.22),ylabel='Accepted fraction',title='H  Rule coverage')
    a[7].legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for c,l in [('#bd5367','RW'),('#999999','Equal'),('#dca75a','Clipped')]],loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    rep=summary['reproduction']['rows']
    for m,c in [('rw','#bd5367'),('mlp_original','#3c77a8'),('oracle_tm','#555555')]:
        rr=[r for r in rep if r['method']==m];a[8].scatter([r['old'] for r in rr],[r['new'] for r in rr],s=10,alpha=.5,color=c,label=m)
    bounds=[min(min(r['old'],r['new']) for r in rep),max(max(r['old'],r['new']) for r in rep)];a[8].plot(bounds,bounds,'--',color='0.4',lw=.8)
    a[8].set(xlabel='Previous EI (bits)',ylabel='Recomputed EI (bits)',title='I  Same-seed reproduction');a[8].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for m,label,color,marker in [('rw','RW: weight + TM','#bd5367','o'),('mlp_original','MLP: fit + predict + TM','#3c77a8','s')]:
        medians=[];lo=[];hi=[]
        for n in DENSE_SIZES:
            rr=[r for r in confirm if r['n']==n and r['rho']==.5]
            vals=np.array([r['timings_seconds']['rw_weight']+r['timings_seconds']['rw'] if m=='rw' else r['timings_seconds']['original_mlp_fit']+r['timings_seconds']['mlp_original'] for r in rr]);q=np.quantile(vals,[.25,.5,.75]);medians.append(q[1]);lo.append(q[1]-q[0]);hi.append(q[2]-q[1])
        a[9].errorbar(DENSE_SIZES,medians,yerr=[lo,hi],label=label,color=color,marker=marker,capsize=2)
    a[9].set(xscale='log',yscale='log',xlabel='Observation pairs, N',ylabel='Partial wall time (s)',title='J  Warm-process timing, fixed method order; median and IQR')
    a[9].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for ax in (a[0], a[9]):
        ax.set_xticks(DENSE_SIZES, labels=['1k','2k','4k','8k','16k','32k','64k'])
        ax.tick_params(axis='x', labelsize=7)
    for ax in (a[1], a[2]):
        ax.set_xticks(DENSE_RHOS, labels=['0','.15','.3','.5','.7','.8','.9'])
        ax.tick_params(axis='x', labelsize=7)
    fig.savefig(dest,dpi=220);plt.close(fig)



def main_noise():
    import run_noise
    ap=argparse.ArgumentParser();ap.add_argument('--base-records',type=Path,required=True);ap.add_argument('--dense-records',type=Path,required=True);ap.add_argument('--dense-summary',type=Path,required=True);ap.add_argument('--noise-records',type=Path,required=True);ap.add_argument('--truth',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    base=[json.loads(p.read_text()) for p in sorted(args.base_records.glob('task_*.json'))];dense=[json.loads(p.read_text()) for p in sorted(args.dense_records.glob('task_*.json'))];extra=[json.loads(p.read_text()) for p in sorted(args.noise_records.glob('task_*.json'))];summary=json.loads(args.dense_summary.read_text());truth=json.loads(args.truth.read_text())
    if (len(base),len(dense),len(extra))!=(900,720,180):raise ValueError('record counts must be 900,720,180')
    if sorted(r['task'] for r in extra)!=list(range(180)):raise ValueError('missing or duplicate noise tasks')
    for r in extra:
        sigma,seed=run_noise.task(r['task'])
        if (r['sigma'],r['seed'],r['n'],r['rho'],r['unit'])!=(sigma,seed,8000,.5,'bits'):raise ValueError('noise configuration mismatch')
        if r['software']!=base[0]['software'] or r['source_sha256']['run.py']!=base[0]['source_sha256']['run.py']:raise ValueError('software or source mismatch')
        if abs(r['truth']-truth[str(sigma)]['ei_bits'])>1e-12 or not all(math.isfinite(v) for v in r['estimates'].values()):raise ValueError('truth or values mismatch')
    if len({r['source_sha256']['run_noise.py'] for r in extra})!=1:raise ValueError('mixed noise source')
    same=[r for r in base if r['role']=='confirm' and r['n']==8000 and r['rho']==.5]
    if len(same)!=30 or sorted(r['seed'] for r in same)!=list(range(20000,20030)):raise ValueError('baseline seed mismatch')
    if any(abs(r['truth']-truth['0.3']['ei_bits'])>1e-12 for r in same):raise ValueError('baseline truth mismatch')
    methods=('rw','mlp_original','mlp_selected','oracle_tm','poly_selected','mlp_known_noise');levels=[]
    for sigma in (.1,.2,.3,.4,.6,.8,1.):
        rr=same if sigma==.3 else [r for r in extra if r['sigma']==sigma]
        if sorted(r['seed'] for r in rr)!=list(range(20000,20030)):raise ValueError('missing noise seeds')
        levels.append({'sigma':sigma,'n':30,'truth_bits':truth[str(sigma)]['ei_bits'],'source':'existing' if sigma==.3 else 'new','mae':{m:interval([abs(r['estimates'][m]-r['truth']) for r in rr]) for m in methods},'bias':{m:interval([r['estimates'][m]-r['truth'] for r in rr]) for m in methods}})
    result={'levels':levels,'n_per_level':30,'unit':'bits','uncertainty':'95% pointwise t interval over 30 paired seeds','n_observations':8000,'rho':.5,'source_sha256':extra[0]['source_sha256'],'note':'sigma=0.3 reused, other levels exploratory; true EI varies with sigma'}
    mi=summarize_mi(base+dense)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'noise_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (args.output/'mi_comparison_summary.json').write_text(json.dumps(mi,indent=2,allow_nan=False))
    plot(base+dense,summary,args.output/'rwei_noise_mi_comparison.png',result,mi)
    print(json.dumps({'noise_records':len(extra),'reused':len(same),'levels':len(levels),'mi_levels':len(mi['levels']),'panel_count':10}))
if __name__=='__main__':main_noise()
