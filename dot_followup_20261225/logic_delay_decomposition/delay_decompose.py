"""Frozen same-model reference and shortlist FO3 delay component arithmetic."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import json,sys,hashlib,math
from pathlib import Path
from itertools import permutations,product
import numpy as np
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'logic_supported_search')]
from search import O,H,c,KEYS,CLASSES,SIG,lock_ns,sha
Z99=norm.ppf(.99)
GROUPS=('CL','Ieff_n','Ieff_p')
def summary(z):
    z=np.asarray(z,float)
    assert len(z) and np.isfinite(z).all()
    return {k:float(v) for k,v in zip(('min','mean','median','max'),(z.min(),z.mean(),np.median(z),z.max()))}
def check_log(a):
    assert np.isfinite(a).all() and (a>0).all()
    return np.log(a)
def grad(L):
    return (L[:,1::2]-L[:,2::2])/.2
def stdev(L):
    return np.linalg.norm(grad(L),axis=1)
def p99(T):
    L=check_log(T)
    return np.exp(L[:,0]+Z99*stdev(L))*1e12
def compute(model,ns,X,V):
    a=np.zeros((13,6));a[1::2]=.1*np.eye(6);a[2::2]=-.1*np.eye(6)
    shifts={k:(a[:,j]*SIG[j])[None,:] for j,k in enumerate(('dLg','dTsh','dW','dTis'))}
    n=model(ns['shape_dict'](X,V,'Wn'),'n',{**shifts,'dVt':a[:,4][None,:]*SIG[4]})
    p=model(ns['shape_dict'](X,V,'Wp'),'p',{**shifts,'dVt':a[:,5][None,:]*SIG[4]})
    kit=c.logic_metrics(n,p);cl=kit['cl']
    bias_n=np.stack([c.ids(n,c.VDD,c.VDD/2),c.ids(n,c.VDD/2,c.VDD)],axis=-1)
    bias_p=np.stack([c.ids(p,c.VDD,c.VDD/2),c.ids(p,c.VDD/2,c.VDD)],axis=-1)
    ine=bias_n.mean(axis=-1);ipe=bias_p.mean(axis=-1)
    load_terms={'intrinsic':.7*c.FANOUT*(n['Cint']+p['Cint']),
                'side':(2*c.FANOUT+2)*(n['Cside']+p['Cside']),
                'junction':n['Cj']+p['Cj'],
                'wire':np.full(cl.shape,c.C_WIRE)}
    D=1/ine+1/ipe
    T=.25*c.VDD*cl*D
    assert np.allclose(T,kit['tpd'],rtol=2e-15,atol=1e-26)
    assert np.allclose(sum(load_terms.values()),cl,rtol=2e-15,atol=1e-30)
    d=p99(T);old=ns['delay'](X,V)
    assert np.max(abs(d-old))<1e-12
    for q in (cl,ine,ipe,T,kit['leak'],*load_terms.values(),bias_n,bias_p):
        assert np.isfinite(q).all() and (q>0).all()
    return {'CL':cl,'Ieff_n':ine,'Ieff_p':ipe,'D':D,'T':T,'p99':d,'leak':kit['leak'],'load_terms':load_terms,'bias_n':bias_n,'bias_p':bias_p,
            'max_old_delay_ps_abs':float(np.max(abs(d-old)))}
def counterfactual(a,b):
    # Set membership includes candidate rather than reference components.
    out={}
    for flags in product((False,True),repeat=3):
        key=frozenset(i for i,v in enumerate(flags) if v)
        cl,ine,ipe=[a[n] if i in key else b[n] for i,n in enumerate(GROUPS)]
        # All-reference has shape (1,13); broadcast to all candidate cells.
        t=.25*c.VDD*cl*(1/ine+1/ipe)
        out[key]=np.broadcast_to(p99(t),a['p99'].shape)
    full=frozenset(range(3));empty=frozenset()
    log={k:np.log(v) for k,v in out.items()}
    phi=np.zeros((len(a['p99']),3))
    for perm in permutations(range(3)):
        s=empty
        for i in perm:
            nxt=s|{i}
            phi[:,i]+=(log[nxt]-log[s])/math.factorial(3)
            s=nxt
    assert np.max(abs(phi.sum(axis=1)-(log[full]-log[empty])))<1e-14
    assert np.max(abs(out[full]-a['p99']))<1e-12
    assert np.max(abs(out[empty]-b['p99']))<1e-12
    return out,phi
def class_summary(a,b,S,dl,cf,phi,V,Vref):
    m=np.asarray(S,bool)
    T0=a['T'][:,0]/b['T'][0,0];C0=a['CL'][:,0]/b['CL'][0,0];D0=a['D'][:,0]/b['D'][0,0]
    q=a['p99']/b['p99'][0]
    vary=Z99*(stdev(check_log(a['T']))-stdev(check_log(b['T']))[0])
    assert np.max(abs(np.log(q)-np.log(C0)-np.log(D0)-vary))<1e-14
    # Signed contributions in natural log units scaled by 100 (not percent changes).
    dec={k:summary(v[m]) for k,v in {'load_100ln':100*np.log(C0),'drive_100ln':100*np.log(D0),'log_SD_penalty_100ln':100*vary,'total_100ln':100*np.log(q)}.items()}
    gv={k:grad(check_log(a[k])) for k in ('CL','D','T')}
    gr={k:grad(check_log(b[k])) for k in ('CL','D','T')}
    assert np.max(abs(gv['CL']+gv['D']-gv['T']))<1e-13
    var_terms=lambda g:(np.sum(g['CL']**2,axis=1),np.sum(g['D']**2,axis=1),2*np.sum(g['CL']*g['D'],axis=1))
    vpart=var_terms(gv);rpart=var_terms(gr)
    assert np.max(abs(sum(vpart)-stdev(check_log(a['T']))**2))<1e-14
    out={'count':int(m.sum()),'actual_speed_pass':int((a['p99'][m]<=dl).sum()),'actual_reference_faster':int((q[m]<1).sum()),
         'actual_delay_proxy_ps':summary(a['p99'][m]),'nominal_delay_ratio':summary(T0[m]),'p99_ratio':summary(q[m]),'log_ratio_decomposition_x100':dec,
         'nominal_CL_ratio':summary(C0[m]),'nominal_reciprocal_Ieff_sum_ratio':summary(D0[m]),
         'nominal_load_constituent_ratio':{k:summary((a['load_terms'][k][:,0]/b['load_terms'][k][0,0])[m]) for k in a['load_terms']},
         'nominal_drive_ratio':{k:summary((a[k][:,0]/b[k][0,0])[m]) for k in ('Ieff_n','Ieff_p')},
         'nominal_bias_current_ratio':{k:{n:summary((a[k][:,0,j]/b[k][0,0,j])[m]) for j,n in enumerate(('high_gate_half_drain','half_gate_high_drain'))} for k in ('bias_n','bias_p')},
         'nominal_leak_ratio':summary((a['leak'][:,0]/b['leak'][0,0])[m]),
         'Vth0_above_reference_count':int((V[m]>Vref).sum()),
         'FD_log_delay_variance_delta_x10000':{k:summary(1e4*(v[m]-r[0])) for k,v,r in zip(('CL_squared','drive_squared','twice_covariance'),vpart,rpart)},
         'FD_log_delay_sd_reference':float(stdev(check_log(b['T']))[0]),
         'FD_log_delay_sd_candidate':summary(stdev(check_log(a['T']))[m]),
         'relative_logp99_shapley_100ln':{k:summary(100*phi[m,i]) for i,k in enumerate(GROUPS)},
         'uniform_all_tape_load_reduction_required_pct':summary(100*(1-dl/a['p99'][m])),
         'uniform_both_drive_increase_required_pct':summary(100*(a['p99'][m]/dl-1.))}
    opts={}
    for k,arr in cf.items():
        replaced='+'.join(n for i,n in enumerate(GROUPS) if i not in k) or 'none'
        opts[replaced]={'delay_only_guard_pass':int((arr[m]<=dl).sum()),'delay_proxy_ps':summary(arr[m])}
    best=np.min(np.stack(list(cf.values())),axis=0)
    out['replace_candidate_component_with_reference']=opts
    out['oracle_best_of_eight_artificial_combinations_delay_ps']=summary(best[m])
    out['oracle_best_delay_only_guard_pass']=int((best[m]<=dl).sum())
    return out

def main():
    for line in (HERE/'INPUTS.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    f=np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False)
    X=f['x'];V=f['Vth0'];assert list(f['keys'])==KEYS and len(X)==len(V)==16
    prior=json.loads((HERE.parent/'logic_supported_search'/'aggregate.json').read_text())
    ra=json.loads((HERE.parent/'logic_risk_engine'/'shortlist_aggregate.json').read_text())
    refa=json.loads((HERE.parent/'official_reference_cond'/'aggregate.json').read_text())
    assert prior['status']=='COMPLETE' and prior['shortlist_union']==16
    assert all(v['stress_both_seed_pass']==v['raw_both_seed_pass']==v['sensitivity_both_seed_pass']==16 for v in prior['verification'].values())
    ref={**c.SPEC['reference_device'],**{k:c.SPEC['reference_logic'][k] for k in ('Wn','Wp','Vth0')}}
    rx=np.array([[ref[k] for k in KEYS]]);rv=np.array([ref['Vth0']]);assert len(rx)==1
    res={};outs={};actual=[];support=None
    for name,model in (('offset_RBF',O.fit_model('kit_area')),('B_RBF',H.fit_model('kit_area'))):
        ns=lock_ns(model);S=ns['support'](X)
        if support is None:support=S
        else:assert np.array_equal(S,support)
        a=compute(model,ns,X,V);b=compute(model,ns,rx,rv)
        bk='offset' if name=='offset_RBF' else 'B_RBF'
        assert abs(b['p99'][0]-refa['results'][bk]['13node_p99_delay_proxy_ps'])<1e-12
        cf,phi=counterfactual(a,b);actual.append(a['p99']);outs[name]=cf
        o={'prior_formula_delay_parity_abs_ps':max(a['max_old_delay_ps_abs'],b['max_old_delay_ps_abs']),'reference_delay_proxy_ps':float(b['p99'][0]),'classes':{}}
        for key,(sl,dl) in CLASSES.items():
            good=S<=sl
            assert int(good.sum())==prior['classes'][key]['independent_eligible_support']
            v=class_summary(a,b,good,dl,cf,phi,V,rv[0])
            if name=='offset_RBF':
                reref=ra['classes'][key]
                assert v['actual_reference_faster']==reref['stress_feasible_lower_than_offset_reference_delay_proxy']
                assert v['actual_speed_pass']==reref['old_speed_guard_and_stress_pass']
                assert abs(v['actual_delay_proxy_ps']['min']-reref['min_delay_ps_stress_supported'])<1e-12
            o['classes'][key]=v
        res[name]=o
        print(name,'formula & archive parity',o['prior_formula_delay_parity_abs_ps'],flush=True)
    worst=np.maximum(*actual);both={}
    for key,(sl,dl) in CLASSES.items():
        s=support<=sl
        assert abs(float(worst[s].min())-prior['classes'][key]['best_stress_stable_worst_model_delay_ps'])<1e-12
        assert int((worst[s]<=dl).sum())==prior['classes'][key]['both_model_speed_pass']
        combo={'+'.join(n for i,n in enumerate(GROUPS) if i not in k) or 'none':int((np.maximum(outs['offset_RBF'][k],outs['B_RBF'][k])[s]<=dl).sum()) for k in outs['offset_RBF']}
        best=np.minimum.reduce([np.maximum(outs['offset_RBF'][k],outs['B_RBF'][k]) for k in outs['offset_RBF']])
        both[key]={'count':int(s.sum()),'unchanged_speed_pass':int((worst[s]<=dl).sum()),'worst_model_actual_delay_ps':summary(worst[s]),
                   'worst_model_uniform_load_reduction_required_pct':summary(100*(1-dl/worst[s])),
                   'worst_model_uniform_both_drive_increase_required_pct':summary(100*(worst[s]/dl-1)),
                   'joint_delay_only_replacement_guard_count':combo,'joint_minimum_over_same_combinations_guard_count':int((best[s]<=dl).sum()),'joint_minimum_over_same_combinations_delay_ps':summary(best[s])}
    report={'scope':'frozen risk-first shortlist+public reference, two existing models, no new shapes or risk reevaluation. Component swaps artificial and not leakage-compatible candidates; no actual score/physical safety','count':16,'stencils_per_shape':13,'unchanged_classes':CLASSES,'input_manifest_sha256':sha(HERE/'INPUTS.sha256'),'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'prior_speed_and_reference_fingerprint_parity':True,'models':res,'both_models':both}
    (HERE/'public_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(both,indent=2),flush=True)
if __name__=='__main__':main()
