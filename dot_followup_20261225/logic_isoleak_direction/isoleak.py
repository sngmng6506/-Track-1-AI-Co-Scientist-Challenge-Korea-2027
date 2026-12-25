"""Fixed deterministic local nominal iso-leak log derivatives, both carriers."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'logic_supported_search')]
from search import O,H,c,KEYS,CLASSES,lock_ns,sha
HSTEP=.01
PROJECTION=.10
DRIFT=.002
BOUNDS=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k] for k in KEYS],float)
SPAN=np.diff(BOUNDS,axis=1).ravel()
VLO,VHI=c.BOUNDS['Vth0'];VSPAN=VHI-VLO
AXES=KEYS+['Wboth']
vecs=np.eye(len(KEYS))*SPAN
wb=np.zeros(len(KEYS));wb[KEYS.index('Wn')]=SPAN[KEYS.index('Wn')];wb[KEYS.index('Wp')]=SPAN[KEYS.index('Wp')]
vecs=np.concatenate([vecs,wb[None,:]],axis=0)
NAMES=('leak','CL','low_n','low_p','high_n','high_p','Ieff_n','Ieff_p','low_comb','high_comb','Ieff_comb','delay','Cside')
IDX={k:i for i,k in enumerate(NAMES)}

def stat(z):
    z=np.asarray(z,float)
    if not len(z):return None
    assert np.isfinite(z).all()
    return dict(min=float(z.min()),mean=float(z.mean()),max=float(z.max()),median=float(np.median(z)))
def legal(X,V):
    return ((X>=BOUNDS[:,0])&(X<=BOUNDS[:,1])).all(axis=1)&(V>=VLO)&(V<=VHI)&c.process_ok({k:X[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')})
def harmonic(n,p):
    return 2/(1/n+1/p)
def evaluate(ns,X,V):
    assert legal(X,V).all()
    n=ns['model'](ns['shape_dict'](X,V,'Wn',expand=False),'n')
    p=ns['model'](ns['shape_dict'](X,V,'Wp',expand=False),'p')
    lown,lowp=[c.ids(cp,c.VDD/2,c.VDD) for cp in (n,p)]
    highn,highp=[c.ids(cp,c.VDD,c.VDD/2) for cp in (n,p)]
    ine,ipe=.5*(lown+highn),.5*(lowp+highp)
    M=c.logic_metrics(n,p)
    ih=harmonic(ine,ipe)
    assert np.allclose(M['tpd'],.5*c.VDD*M['cl']/ih,rtol=2e-15,atol=1e-26)
    z=np.column_stack([M['leak'],M['cl'],lown,lowp,highn,highp,ine,ipe,harmonic(lown,lowp),harmonic(highn,highp),ih,M['tpd'],n['Cside']+p['Cside']])
    assert np.isfinite(z).all() and (z>0).all()
    return np.log(z)
def masked(ns,X,V,mask):
    z=np.full((len(X),len(NAMES)),np.nan)
    if mask.any():
        try:z[mask]=evaluate(ns,X[mask],V[mask])
        except (ValueError,AssertionError,FloatingPointError):
            for i in np.flatnonzero(mask):
                try:z[i]=evaluate(ns,X[i:i+1],V[i:i+1])[0]
                except (ValueError,AssertionError,FloatingPointError):pass
    return z
def valid(a):return np.isfinite(a).all(1)
def one(name,model,X,V,S):
    ns=lock_ns(model);assert np.array_equal(ns['support'](X),S)
    base=evaluate(ns,X,V)
    p99=ns['delay'](X,V)
    vp=V+HSTEP*VSPAN;vm=V-HSTEP*VSPAN
    lv=legal(X,vp)&legal(X,vm)
    zvp=masked(ns,X,vp,lv);zvm=masked(ns,X,vm,lv)
    gv=(zvp-zvm)/(2*HSTEP)
    vgood=lv&valid(zvp)&valid(zvm)&(zvp[:,0]<base[:,0])&(zvm[:,0]>base[:,0])&(gv[:,0]<0.)
    out={}
    for axis,step in zip(AXES,vecs):
        xp=X+HSTEP*step;xm=X-HSTEP*step
        fixed=legal(xp,V)&legal(xm,V)&vgood
        zp=masked(ns,xp,V,fixed);zm=masked(ns,xm,V,fixed)
        usable=fixed&valid(zp)&valid(zm)
        gx=(zp-zm)/(2*HSTEP)
        chain=np.full(len(X),np.nan);chain[usable]=-gx[usable,0]/gv[usable,0]
        adj=gx+chain[:,None]*gv
        assert np.max(abs(adj[usable,0]),initial=0.)<1e-12
        assert np.max(abs(adj[usable,IDX['delay']]-adj[usable,IDX['CL']]+adj[usable,IDX['Ieff_comb']]),initial=0.)<2e-12
        cvp=V+HSTEP*VSPAN*chain;cvm=V-HSTEP*VSPAN*chain
        both=usable&legal(xp,cvp)&legal(xm,cvm)
        cp=masked(ns,xp,cvp,both);cm=masked(ns,xm,cvm,both)
        finite=both&valid(cp)&valid(cm)
        drift=np.maximum(abs(cp[:,0]-base[:,0]),abs(cm[:,0]-base[:,0]))
        stable=finite&(drift<=DRIFT)
        fd=(cp-cm)/(2*HSTEP)
        support_endpoint=np.maximum(ns['support'](xp),ns['support'](xm))
        # Only geometric support probabilities are used for the un-evaluated projection.
        proj={}
        for sign in (-1,1):
            xu=X+sign*PROJECTION*step;vu=V+sign*PROJECTION*VSPAN*chain
            lg=usable&legal(xu,vu);delta=sign*PROJECTION*adj
            proj[sign]={'legal':lg,'support':ns['support'](xu),'delta':delta,
                       'projected_delay_proxy_ps':p99*np.exp(delta[:,IDX['delay']])}
        out[axis]={'usable':usable,'finite':finite,'stable':stable,'support_endpoint':support_endpoint,'der':adj,'combined_fd':fd,'drift':drift,'dV_norm':chain,'projection':proj}
    return out,p99,vgood

def main():
    for line in (HERE/'INPUTS.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    f=np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False);X=f['x'];V=f['Vth0']
    assert list(f['keys'])==KEYS and len(X)==len(V)==16 and legal(X,V).all()
    prior=json.loads((HERE.parent/'logic_supported_search'/'aggregate.json').read_text())
    assert prior['status']=='COMPLETE' and all(v['stress_both_seed_pass']==16 for v in prior['verification'].values())
    M={'offset_RBF':O.fit_model('kit_area'),'B_RBF':H.fit_model('kit_area')}
    S=lock_ns(M['offset_RBF'])['support'](X)
    for k,(sl,dl) in CLASSES.items():assert int((S<=sl).sum())==prior['classes'][k]['independent_eligible_support']
    data={};p99={};vgood={}
    for name,m in M.items():
        data[name],p99[name],vgood[name]=one(name,m,X,V,S)
        print(name,'completed all pre-locked axes',flush=True)
    a,b=data.values()
    worst=np.maximum(*p99.values())
    for cl,(sl,dl) in CLASSES.items():
        assert abs(worst[S<=sl].min()-prior['classes'][cl]['best_stress_stable_worst_model_delay_ps'])<1e-12
    results={}
    for axis in AXES:
        A=a[axis];B=b[axis]
        use=A['usable']&B['usable'];fin=A['finite']&B['finite'];stable=A['stable']&B['stable']
        da=A['der'];db=B['der'];fa=A['combined_fd'];fb=B['combined_fd']
        o={'both_models_usable_count':int(use.sum()),'both_models_legal_combined_endpoint_count':int(fin.sum()),'both_models_leak_stable_endpoint_count':int(stable.sum()),
           'per_model_usable_count':{k:int(v[axis]['usable'].sum()) for k,v in data.items()},
           'analytic_chain_log_derivative':{k:{'offset':stat(da[stable,j]),'B_RBF':stat(db[stable,j]),'sign_agreement_both':int(((np.sign(da[:,j])==np.sign(db[:,j]))&stable).sum()),
                   'analytic_vs_combined_endpoint_sign_agreement_offset':int(((np.sign(da[:,j])==np.sign(fa[:,j]))&stable).sum()),
                   'analytic_vs_combined_endpoint_sign_agreement_B_RBF':int(((np.sign(db[:,j])==np.sign(fb[:,j]))&stable).sum()),
                   'max_abs_analytic_vs_combined_endpoint_derivative_diff':float(max(np.max(abs(da[stable,j]-fa[stable,j]),initial=0),np.max(abs(db[stable,j]-fb[stable,j]),initial=0)))}
                                    for j,k in enumerate(NAMES) if k!='leak'},
           'actual_combined_endpoint_max_abs_log_leak_drift_on_legal_both':stat(np.maximum(A['drift'],B['drift'])[fin]),
           'compensating_Vth_volts_per_full_normalized_axis':{'offset':stat((VSPAN*A['dV_norm'])[stable]),'B_RBF':stat((VSPAN*B['dV_norm'])[stable])}}
        for sign in (-1,1):
            p=A['projection'][sign];q=B['projection'][sign]
            key='minus' if sign<0 else 'plus'
            dirres={}
            for cl,(sl,dl) in CLASSES.items():
                s=S<=sl
                small=stable&s&(A['support_endpoint']<=sl)&(B['support_endpoint']<=sl)
                elig=small&p['legal']&q['legal']&(p['support']<=sl)&(q['support']<=sl)
                gain=np.minimum(np.expm1(p['delta'][:,IDX['Ieff_comb']]),np.expm1(q['delta'][:,IDX['Ieff_comb']]))
                low=np.minimum(np.expm1(p['delta'][:,IDX['low_comb']]),np.expm1(q['delta'][:,IDX['low_comb']]))
                high=np.minimum(np.expm1(p['delta'][:,IDX['high_comb']]),np.expm1(q['delta'][:,IDX['high_comb']]))
                cap=np.maximum(np.expm1(p['delta'][:,IDX['CL']]),np.expm1(q['delta'][:,IDX['CL']]))
                nominal_delay=np.maximum(np.expm1(p['delta'][:,IDX['delay']]),np.expm1(q['delta'][:,IDX['delay']]))
                bothP=np.maximum(p['projected_delay_proxy_ps'],q['projected_delay_proxy_ps'])
                dirres[cl]={'two_model_small_endpoint_support_count':int(small.sum()),'projection_legal_support_count':int(elig.sum()),'projected_both_low_comb_gain_pct':stat(100*low[elig]),'projected_both_high_comb_gain_pct':stat(100*high[elig]),'projected_both_Ieff_comb_gain_pct':stat(100*gain[elig]),'projected_worst_CL_change_pct':stat(100*cap[elig]),'projected_worst_nominal_delay_change_pct':stat(100*nominal_delay[elig]),
                            'both_low_comb_positive_count':int((elig&(low>0)).sum()),'both_Ieff_comb_positive_count':int((elig&(gain>0)).sum()),'both_Ieff_comb_gain_ge10pct_and_CL_nonincrease_count':int((elig&(gain>=.1)&(cap<=0)).sum()),
                            'projected_old_speed_guard_if_log_SD_unchanged_count':int((elig&(bothP<=dl)).sum())}
            o['projected_'+key]=dirres
        results[axis]=o
        print(axis,'stable',int(stable.sum()),flush=True)
    r={'scope':'fixed 16 local nominal iso-leak differential; approximate ±1% finite chain validation and untested ±10% algebraic extrapolation only, no optimizer, raw-risk/score or physical safety', 'stencil_step_normalized':HSTEP,'algebraic_projection_normalized':PROJECTION,'combined_max_abs_log_leak_drift_allowed':DRIFT,'both_model_Vth_derivative_usable_count':int(np.logical_and.reduce(list(vgood.values())).sum()),'class_counts':{k:int((S<=sl).sum()) for k,(sl,dl) in CLASSES.items()},'results':results,'prior_delay_fingerprint':True,'input_manifest_sha256':sha(HERE/'INPUTS.sha256'),'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'public_summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    # Compact public: means/rank agreement, all 18 directional counts and means.
    for v in r['results'].values():
        for z in v['analytic_chain_log_derivative'].values():
            z['offset']=None if z['offset'] is None else z['offset']['mean']
            z['B_RBF']=None if z['B_RBF'] is None else z['B_RBF']['mean']
        for k in ('projected_plus','projected_minus'):
            for g in v[k].values():
                for a,b in list(g.items()):
                    if isinstance(b,dict):g[a]={'mean':b['mean'],'max':b['max'],'min':b['min']}
    (HERE/'public_compact.json').write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
