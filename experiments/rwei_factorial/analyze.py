"""Validate the completed factorial records, compute frozen comparisons, and render one figure."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.stats import t,ttest_1samp,binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import task

SIZES=(1000,8000,32000);RHOS=(0.,.5,.9);METHODS=('rw','mlp_original','mlp_selected','poly_selected','oracle_tm')
COLORS={'rw':'#bd5367','mlp_original':'#3c77a8','mlp_selected':'#679eae','poly_selected':'#ad8634','oracle_tm':'#555555'}
def interval(x):
    x=np.asarray(x,dtype=float); mean=float(x.mean());half=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return [mean,mean-half,mean+half]
def rate(k,n):
    if n==0:return {'count':int(k),'denominator':int(n),'value':None,'ci95':None}
    ci=binomtest(int(k),int(n)).proportion_ci(confidence_level=.95,method='exact')
    return {'count':int(k),'denominator':int(n),'value':k/n,'ci95':[float(ci.low),float(ci.high)]}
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
        accepted=[r for r in group if r['diagnostics'][method]['ess_ratio']>=threshold];bad=[r for r in group if err(r,method)>.05];ok=[r for r in group if err(r,method)<=.05]
        return {'coverage':rate(len(accepted),len(group)), 'false_accept_among_accepted':rate(sum(err(r,method)>.05 for r in accepted),len(accepted)),
                'false_accept_among_inaccurate':rate(sum(r['diagnostics'][method]['ess_ratio']>=threshold for r in bad),len(bad)),
                'false_reject_among_accurate':rate(sum(r['diagnostics'][method]['ess_ratio']<threshold for r in ok),len(ok))}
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
    confirm=[r for r in rows if r['role']=='confirm'];transfer=[r for r in rows if r['role']=='transfer'];cells=summary['cells']
    def cell(n,rho):return next(c for c in cells if c['n']==n and c['rho']==rho)
    # a: sample-size slice of the new factorial data
    for m in ('rw','mlp_original','oracle_tm'):
        vals=[cell(n,.5)['mae'][m] for n in SIZES];a[0].errorbar(SIZES,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker='o',capsize=2,label=m,color=COLORS[m])
    a[0].set(xscale='log',xlabel='Observation pairs, N',ylabel='Absolute error (bits)',title='A  Sample size (ρ = 0.5)');a[0].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for n,marker in zip(SIZES,('o','s','^')):
        vals=[cell(n,rho)['mae']['rw'] for rho in RHOS];a[1].errorbar(RHOS,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker=marker,capsize=2,label=f'N={n:,}')
    a[1].set(xlabel='Copula parameter ρ',ylabel='RW absolute error (bits)',title='B  N × ρ interaction');a[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    # c paired contrasts
    for n,marker in zip(SIZES,('o','s','^')):
        vals=[cell(n,rho)['delta_rw_minus_original_abs_error'] for rho in RHOS]
        a[2].errorbar(RHOS,[v[0] for v in vals],yerr=[[v[0]-v[1] for v in vals],[v[2]-v[0] for v in vals]],marker=marker,capsize=2,label=f'N={n:,}')
    a[2].axhline(0,color='0.45',ls='--',lw=.7);a[2].set(xlabel='Copula parameter ρ',ylabel='RW − MLP error (bits)',title='C  Paired accuracy contrast');a[2].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for rho,c in zip(RHOS,('#4575a7','#d99d35','#c7515e')):
        rr=[r for r in confirm if r['rho']==rho];a[3].scatter([r['diagnostics']['rw']['ess_ratio'] for r in rr],[err(r,'rw') for r in rr],s=9,alpha=.45,color=c,label=f'ρ={rho:g}')
    a[3].axhline(.05,color='0.3',ls='--',lw=.8);threshold=summary['threshold']
    if threshold is not None:a[3].axvline(threshold,color='0.3',ls=':',lw=.8)
    a[3].set(xlabel='Estimated ESS/N',ylabel='RW absolute error (bits)',title='D  Held-out diagnostic');a[3].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for m in ('rw','mlp_original','mlp_selected','poly_selected'):
        vals=[cell(n,.9)['mae'][m] for n in SIZES];a[4].plot(SIZES,[v[0] for v in vals],marker='o',label=m,color=COLORS[m])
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
            z=v['value'];lo,hi=v['ci95'];a[6].errorbar(i,z,yerr=[[z-lo],[hi-z]],fmt='o',capsize=3,color='#bd5367');a[6].annotate(f"{v['count']}/{v['denominator']}",(i,z),xytext=(0,6),textcoords='offset points',ha='center',fontsize=7)
    a[6].set(xticks=range(6),xticklabels=labs,ylim=(-.03,1.06),ylabel='Inaccurate among accepted',title='G  Frozen ESS rule: false acceptance');a[6].tick_params(axis='x',labelrotation=30,labelsize=6)
    if threshold is None:a[6].text(.5,.5,'No qualifying threshold',transform=a[6].transAxes,ha='center')
    for i,population in enumerate(('confirm','new_mechanism')):
        for j,m in enumerate(('rw','equal','clipped50')):
            v=summary['gate'][population][m]
            if v is not None:a[7].bar(i*4+j,v['coverage']['value'],color=('#bd5367','#999999','#dca75a')[j]);a[7].text(i*4+j,v['coverage']['value']+.02,f"{v['coverage']['count']}/{v['coverage']['denominator']}",ha='center',fontsize=7)
    a[7].set(xticks=(1,5),xticklabels=('Original\nnew seeds','New\nmechanism'),ylim=(0,1.16),ylabel='Accepted fraction',title='H  Rule coverage')
    a[7].legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for c,l in [('#bd5367','RW'),('#999999','Equal'),('#dca75a','Clipped')]],loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    rep=summary['reproduction']['rows']
    for m,c in [('rw','#bd5367'),('mlp_original','#3c77a8'),('oracle_tm','#555555')]:
        rr=[r for r in rep if r['method']==m];a[8].scatter([r['old'] for r in rr],[r['new'] for r in rr],s=10,alpha=.5,color=c,label=m)
    bounds=[min(min(r['old'],r['new']) for r in rep),max(max(r['old'],r['new']) for r in rep)];a[8].plot(bounds,bounds,'--',color='0.4',lw=.8)
    a[8].set(xlabel='Previous EI (bits)',ylabel='Recomputed EI (bits)',title='I  Same-seed reproduction');a[8].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    for m,label,color,marker in [('rw','RW: weight + TM','#bd5367','o'),('mlp_original','MLP: fit + predict + TM','#3c77a8','s')]:
        medians=[];lo=[];hi=[]
        for n in SIZES:
            rr=[r for r in confirm if r['n']==n and r['rho']==.5]
            vals=np.array([r['timings_seconds']['rw_weight']+r['timings_seconds']['rw'] if m=='rw' else r['timings_seconds']['original_mlp_fit']+r['timings_seconds']['mlp_original'] for r in rr]);q=np.quantile(vals,[.25,.5,.75]);medians.append(q[1]);lo.append(q[1]-q[0]);hi.append(q[2]-q[1])
        a[9].errorbar(SIZES,medians,yerr=[lo,hi],label=label,color=color,marker=marker,capsize=2)
    a[9].set(xscale='log',yscale='log',xlabel='Observation pairs, N',ylabel='Partial wall time (s)',title='J  Warm-process timing, fixed method order; median and IQR')
    a[9].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=7)
    fig.savefig(dest,dpi=220);plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--records',type=Path,required=True);ap.add_argument('--legacy',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();files=sorted(a.records.glob('task_*.json'))
    if len(files)!=900:raise ValueError(f'expected 900 result files, got {len(files)}')
    rows=[json.loads(p.read_text()) for p in files];ids=[r['task'] for r in rows]
    if sorted(ids)!=list(range(900)):raise ValueError('missing or duplicated task id')
    if any(r['source_sha256'] != rows[0]['source_sha256'] for r in rows):raise ValueError('mixed source versions')
    if any(r['software'] != rows[0]['software'] for r in rows):raise ValueError('mixed software versions')
    for r in rows:
        role,mech,seed,n,rho=task(r['task'])
        if (r['role'],r['mechanism'],r['seed'],r['n'],r['rho'])!=(role,mech,seed,n,rho):raise ValueError(f'config mismatch {r["task"]}')
        if not all(math.isfinite(v) for v in r['estimates'].values()):raise ValueError('nonfinite')
    a.output.mkdir(parents=True,exist_ok=True);summary=summarize(rows,json.loads(a.legacy.read_text()));(a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));plot(rows,summary,a.output/'rwei_factorial_full.png')
    print(json.dumps({'count':len(rows),'threshold':summary['threshold'],'reproduction_max_abs':summary['reproduction']['max_abs_difference'],'interaction':summary['exploratory_interaction']}))
if __name__=='__main__':main()
