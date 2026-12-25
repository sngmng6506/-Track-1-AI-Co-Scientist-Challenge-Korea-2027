"""Independent exact cached audit of an already frozen private shortlist."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import ast,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc,norm
from engine import risks_multi,KEYS,c,G,offset_circuit_model
HERE=Path(__file__).resolve().parent;P=HERE.parent/'logic_supported_search'
SRC=HERE.parent/'practical'/'conditional_logic.py'
CAPS={'stress':3e-9/1.35,'raw':3e-9,'sensitivity':2.645e-9}
LIMS=np.array([.001090908,.01,.01])
CLASSES={'A':(.75,6.60),'B':(.35,6.85)}
SIG=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
SEEDS=(271208,271220)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(x,msg):
    if not bool(x):raise ValueError(msg)
def main():
    pn=P/'private_shortlist.npz';prior=json.loads((P/'aggregate.json').read_text())
    need(prior['status']=='COMPLETE','prior search status')
    need(sha(SRC)==prior['original_conditional_sha256']=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286','original source fingerprint')
    with np.load(pn,allow_pickle=False) as f:
        X=np.array(f['x']);V=np.array(f['Vth0']);need(list(f['keys'])==KEYS,'key sequence')
    need(len(X)==prior['shortlist_union'] and np.isfinite(X).all() and np.isfinite(V).all(),'frozen inputs')
    m=offset_circuit_model.fit_model('kit_area')
    tree=ast.parse(SRC.read_text());names={'shape_dict','cond_batch','risk','support','delay'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    need({n.name for n in tree.body}==names,'locked functions')
    ns={'np':np,'c':c,'G':G,'ndtr':ndtr,'keys':KEYS,'sig':SIG,'z99':norm.ppf(.99),'model':m,'leakcap':CAPS['stress']}
    exec(compile(tree,str(SRC),'exec'),ns)
    old=[];new=[];meta={}
    for seed in SEEDS:
        Z=norm.ppf(qmc.Sobol(5,scramble=True,seed=seed).random_base2(12))*SIG
        t=time.perf_counter();a=[]
        for cap in CAPS.values():
            ns['leakcap']=cap;a.append(ns['risk'](X,V,Z))
        wall_old=time.perf_counter()-t
        diag={};t=time.perf_counter();b=risks_multi(m,X,V,Z,list(CAPS.values()),chunk=8,diagnostics=diag)
        wall_new=time.perf_counter()-t
        a=np.stack(a);old.append(a);new.append(b)
        delta=float(np.max(abs(a-b)));flips=int(np.sum((a<=LIMS[:,None])!=(b<=LIMS[:,None])))
        need(delta<=1e-12 and flips==0,'parity')
        meta[str(seed)]={'max_abs_probability_difference':delta,'decision_flips':flips,'solver_counts':diag,
                         'original_repeated_wall_s':wall_old,'cached_fast_wall_s':wall_new,'speedup':wall_old/wall_new}
    old=np.stack(old).transpose(2,0,1);new=np.stack(new).transpose(2,0,1)
    D=ns['delay'](X,V);S=ns['support'](X)
    valid=np.isfinite(D)&np.isfinite(new).all((1,2))
    gates=(new<=LIMS[None,None,:]).all(1)&valid[:,None]
    verification={'valid':int(valid.sum()),**{k+'_both_seed_pass':int(gates[:,j].sum())for j,k in enumerate(CAPS)}}
    for j,cap in enumerate(CAPS):
        f=new[valid,:,j];verification[cap+'_minimax_risk']=float(f.max(1).min());verification[cap+'_mean_of_seed_means']=float(f.mean())
    prev=prior['verification']['offset_RBF']
    for k,v in verification.items():
        need(np.isclose(v,prev[k],rtol=1e-10,atol=1e-12),'prior offset fingerprint '+k)
    ref={**c.SPEC['reference_device'],**{k:c.SPEC['reference_logic'][k]for k in ('Wn','Wp','Vth0')}}
    refD=float(ns['delay'](np.array([[ref[k]for k in KEYS]]),np.array([ref['Vth0']]))[0])
    summary={}
    for key,(sl,dl) in CLASSES.items():
        good=valid&(S<=sl)&gates[:,0]
        idx=good&(D<=dl)
        improvement=100*(1-D[good]/refD)
        summary[key]={'support_stress_both_seed_pass':int(good.sum()),'old_speed_guard_and_stress_pass':int(idx.sum()),
                      'stress_feasible_lower_than_offset_reference_delay_proxy':int((D[good]<refD).sum()),
                      'min_delay_ps_stress_supported':float(D[good].min()) if good.any()else None,
                      'proxy_relative_delay_reduction_percent':{'min':float(improvement.min()),'mean':float(improvement.mean()),'max':float(improvement.max())}if good.any()else None}
    result={'scope':'already frozen shortlist independent offset-only model arithmetic, not score, safety or adoption','prior_search_aggregate_sha256':sha(P/'aggregate.json'),
            'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'SHORTLIST_LOCK.md'),'count':len(X),'seeds':list(SEEDS),
            'by_seed':meta,'verification':verification,'prior_offset_fingerprint_exact_tolerance':True,
            'same_offset_model_reference_13node_delay_proxy_ps':refD,'classes':summary}
    (HERE/'shortlist_aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
