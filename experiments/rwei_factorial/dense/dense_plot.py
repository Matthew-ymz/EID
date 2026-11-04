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
COLORS={'rw':'#bd5367','mlp_original':'#3c77a8','mlp_selected':'#679eae','poly_selected':'#ad8634','oracle_tm':'#555555'}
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

def plot(rows,summary,dest):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(15,14),constrained_layout=True);grid=fig.add_gridspec(4,3)
    a=[fig.add_subplot(grid[i//3,i%3]) for i in range(9)]+[fig.add_subplot(grid[3,:])]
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
    for m in ('rw','mlp_original','mlp_selected','poly_selected'):
        vals=[cell(n,.9)['mae'][m] for n in DENSE_SIZES];a[4].errorbar(DENSE_SIZES,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker='o',capsize=2,label=m,color=COLORS[m])
    a[4].set(xscale='log',xlabel='Observation pairs, N',ylabel='MAE (bits)',title='E  Stronger baselines (ρ = 0.9)');a[4].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    methods=['mlp_original','mlp_known_noise','mlp_selected','poly_selected','rw','rw_crossfit'];means=[];cis=[]
    rr=[r for r in confirm if r['n']==8000 and r['rho']==.5]
    for m in methods:
        ci=interval([err(r,m) for r in rr]);means.append(ci[0]);cis.append((ci[0]-ci[1],ci[2]-ci[0]))
    yy=np.arange(len(methods));a[5].errorbar(means,yy,xerr=np.array(cis).T,fmt='o',capsize=2,color='#4b6483');a[5].set(yticks=yy,yticklabels=methods,xlabel='Absolute error (bits)',title='F  Noise and cross-fit sensitivity');a[5].invert_yaxis()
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
    for ax in (a[0], a[4], a[9]):
        ax.set_xticks(DENSE_SIZES, labels=['1k','2k','4k','8k','16k','32k','64k'])
        ax.tick_params(axis='x', labelsize=7)
    for ax in (a[1], a[2]):
        ax.set_xticks(DENSE_RHOS, labels=['0','.15','.3','.5','.7','.8','.9'])
        ax.tick_params(axis='x', labelsize=7)
    fig.savefig(dest,dpi=220);plt.close(fig)


def main_dense():
    import run_dense
    ap=argparse.ArgumentParser();ap.add_argument('--base-records',type=Path,required=True);ap.add_argument('--base-summary',type=Path,required=True);ap.add_argument('--extra-records',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    basefiles=sorted(a.base_records.glob('task_*.json'));extrafiles=sorted(a.extra_records.glob('task_*.json'))
    if len(basefiles)!=900 or len(extrafiles)!=720:raise ValueError(f'Expected 900 + 720 records, got {len(basefiles)} + {len(extrafiles)}')
    base=[json.loads(p.read_text()) for p in basefiles];extra=[json.loads(p.read_text()) for p in extrafiles];summary=json.loads(a.base_summary.read_text())
    if sorted(r['task'] for r in base)!=list(range(900)) or sorted(r['task'] for r in extra)!=list(range(900,1620)):raise ValueError('missing or duplicated tasks')
    if any(r['source_sha256'] != base[0]['source_sha256'] or r['software']!=base[0]['software'] for r in extra):raise ValueError('base/extension source or runtime mismatch')
    if len({r['extension_sha256'] for r in extra})!=1:raise ValueError('mixed extension source')
    for r in extra:
        role,mech,seed,n,rho=run_dense.task(r['task']-900)
        if (r['role'],r['mechanism'],r['seed'],r['n'],r['rho'])!=('densify',mech,seed,n,rho):raise ValueError('extension configuration mismatch')
        if r['truth']!=base[0]['truth'] or not all(math.isfinite(v) for v in r['estimates'].values()):raise ValueError('truth or finite-value mismatch')
    cells=list(summary['cells'])
    for n,rho in run_dense.CELLS:
        rr=sorted([r for r in extra if r['n']==n and r['rho']==rho],key=lambda x:x['seed'])
        if [r['seed'] for r in rr]!=list(range(20000,20030)):raise ValueError('missing or wrong seed')
        delta=[err(r,'rw')-err(r,'mlp_original') for r in rr]
        cells.append({'n':n,'rho':rho,'replicates':30,'mae':{m:interval([err(r,m) for r in rr]) for m in METHODS},'delta_rw_minus_original_abs_error':interval(delta),'mean_ess_ratio':float(np.mean([r['diagnostics']['rw']['ess_ratio'] for r in rr])),'exploratory':True})
    if len(cells)!=33 or len({(c['n'],c['rho']) for c in cells})!=33:raise ValueError('incorrect condition counts')
    summary['cells']=cells;summary['extension']={'added_conditions':24,'added_runs':720,'original_conditions':9,'seed_start':20000,'seed_end':20029,'inference':'exploratory; original nine-condition Holm family unchanged','threshold_and_gate':'original frozen data, unchanged','extension_sha256':extra[0]['extension_sha256']}
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'summary_dense.json').write_text(json.dumps(summary,indent=2,allow_nan=False));plot(base+extra,summary,a.output/'rwei_factorial_dense.png')
    print(json.dumps({'base_records':len(base),'extension_records':len(extra),'total_cells':len(cells),'threshold':summary['threshold']}))
if __name__=='__main__':main_dense()
