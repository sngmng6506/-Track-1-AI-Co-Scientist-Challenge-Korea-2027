"""One parent-frozen old candidate, independent high-node conditional risk diagnostic."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm,qmc
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'logic_risk_engine'),str(HERE.parent/'logic_supported_search')]
from engine import cache,risks_cached,c,G,KEYS
from search import O,H,SIG,CLASSES,lock_ns
CAND=HERE.parent/'logic_priority_candidate'/'private_frozen_candidate.npz'
SEEDS=(271298,271299)
EXPS=(12,14,15)
CAPS={'stress':(3e-9/1.35,.001090908),'raw':(3e-9,.01),'scenario':(2.645e-9,.01)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slice_cache(z,n):return (z[0][:,:n],{k:v[:,:n] for k,v in z[1].items()})
def risk(z,cap,fast=True,diag=None):
    v=risks_cached(z,cap,fast,diagnostics=diag);assert v.shape==(1,) and np.isfinite(v).all()
    return float(v[0])
def quantile(z):
    lo=1e-12;hi=30e-9;rl=risk(z,lo);rh=risk(z,hi)
    if not rl>.01 or not rh<=.01:
        return {'status':'HOLD_BRACKET','initial_prob_at_low':rl,'initial_prob_at_high':rh}
    for _ in range(24):
        m=.5*(lo+hi);q=risk(z,m)
        assert rl+1e-12>=q>=rh-1e-12
        if q>.01:lo=m;rl=q
        else:hi=m;rh=q
    assert rl>.01 and rh<=.01
    return {'status':'BRACKET','p99_lower_nA':float(lo*1e9),'p99_upper_nA':float(hi*1e9),'p99_mid_nA':float(.5*(lo+hi)*1e9),'width_nA':float((hi-lo)*1e9),'prob_at_lower':rl,'prob_at_upper':rh}
def main():
    assert CAND.is_file()
    # The manifest is fixed only once the parent's private frozen input exists.
    candidate_sha=sha(CAND)
    manifest=HERE/'INPUTS.sha256'
    names=[CAND,HERE.parent/'practical'/'conditional_logic.py',HERE.parent/'logic_risk_engine'/'engine.py']
    manifest_content=''.join(sha(p)+'  '+str(p.relative_to(HERE.parent))+'\n' for p in names)
    if manifest.exists():assert manifest.read_text()==manifest_content
    else:manifest.write_text(manifest_content)
    with np.load(CAND,allow_pickle=False) as f:
        X=np.array(f['x']);V=np.array(f['Vth0']);assert list(f['keys'])==KEYS
        assigned=str(np.asarray(f['class_label']).item());sl,dl=CLASSES[assigned]
        assert float(np.asarray(f['support_cap']).item())==sl and float(np.asarray(f['speed_cap_ps']).item())==dl
    assert X.shape==(1,len(KEYS)) and V.shape==(1,) and np.isfinite(X).all() and np.isfinite(V).all()
    bounds=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k] for k in KEYS])
    assert ((X>=bounds[:,0])&(X<=bounds[:,1])).all() and ((V>=c.BOUNDS['Vth0'][0])&(V<=c.BOUNDS['Vth0'][1])).all()
    assert c.process_ok({k:X[:,j] for j,k in enumerate(KEYS) if k not in ('Wn','Wp')}).all()
    assert sha(CAND)==candidate_sha
    models={'offset_RBF':O.fit_model('kit_area'),'B_RBF':H.fit_model('kit_area')}
    tapes={s:norm.ppf(qmc.Sobol(5,scramble=True,seed=s).random_base2(EXPS[-1]))*SIG[None,:] for s in SEEDS}
    assert all(np.isfinite(z).all() and z.shape==(2**EXPS[-1],5) for z in tapes.values())
    out={};parity=0.;support=None
    for name,m in models.items():
        ns=lock_ns(m);S=float(ns['support'](X)[0]);delay=float(ns['delay'](X,V)[0])
        if support is None:support=S
        else:assert support==S
        records={};caches=[]
        for seed,Z in tapes.items():
            ch=cache(m,X,V,Z);caches.append(ch)
            diag={};prefix={str(e):{} for e in EXPS};fp=0.
            for cap_name,(cap,target) in CAPS.items():
                for e in EXPS:
                    ca=ch if e==EXPS[-1] else slice_cache(ch,2**e)
                    q=risk(ca,cap,True,diag if e==EXPS[-1] else None)
                    prefix[str(e)][cap_name]={'probability':q,'passes':q<=target}
                old=risk(ch,cap,False);q=prefix[str(EXPS[-1])][cap_name]['probability']
                fp=max(fp,abs(old-q));assert abs(old-q)<=1e-12 and (old<=target)==(q<=target)
            Q=quantile(ch)
            r={'prefixes':prefix,'p99_integrated_bracket':Q,'legacy_full_cap_max_abs':fp,'solver_full_caps':diag}
            records[str(seed)]=r;parity=max(parity,fp)
            print(name,seed,prefix[str(EXPS[-1])],Q,flush=True)
            assert sha(CAND)==candidate_sha
        full=str(EXPS[-1]);joint={}
        for key,(cap,target) in CAPS.items():
            a=np.array([records[str(s)]['prefixes'][full][key]['probability'] for s in SEEDS])
            b=np.array([[records[str(s)]['prefixes'][str(e)][key]['probability'] for e in EXPS] for s in SEEDS])
            joint[key]={'full_mean':float(a.mean()),'full_min':float(a.min()),'full_max':float(a.max()),'full_seed_spread':float(a.max()-a.min()),'max_14vs15_abs_delta':float(np.max(abs(b[:,1]-b[:,2]))),'max_12vs15_abs_delta':float(np.max(abs(b[:,0]-b[:,2]))),'both_full_seeds_pass':bool((a<=target).all()),'all_seed_prefixes_pass':bool((b<=target).all())}
        a,p=caches[0];b,q=caches[1]
        both=(np.concatenate([a,b],axis=1),{k:np.concatenate([p[k],q[k]],axis=1) for k in p})
        out[name]={'13node_delay_proxy_ps':delay,'box_exit_support_probability':S,'per_seed':records,'across_seed':joint,'pooled_p99_integrated_bracket':quantile(both)}
        print(name,'pooled done',flush=True)
    gates={}
    for cls,(sl,dl) in CLASSES.items():
        box=support<=sl;speed=all(v['13node_delay_proxy_ps']<=dl for v in out.values())
        caps={k:all(x['across_seed'][k]['both_full_seeds_pass'] for x in out.values()) for k in CAPS}
        g={'old_support_pass':box,'old_two_model_speed_pass':speed,'two_model_two_seed_full_cap_pass':caps,'old_strict_joint':box and speed and caps['stress'],'diagnostic_raw_speed_support':box and speed and caps['raw'],'diagnostic_scenario_speed_support':box and speed and caps['scenario']}
        gates[cls]=g
    report={'scope':'one pre-existing parent-frozen candidate only, new model-conditional independently scrambled fixed tapes; finite Sobol estimates, not actual p99, no selection, physical safety or official score','one_frozen_input_sha256':candidate_sha,'input_manifest_sha256':sha(manifest),'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'seeds':SEEDS,'powers':EXPS,'model_tape_memberships':2*len(SEEDS)*2**EXPS[-1],'caps_nA_targets':{k:(v*1e9,t) for k,(v,t) in CAPS.items()},'models':out,'full_legacy_cap_probability_parity_max_abs':parity,'old_gates':gates,'assigned_original_class_gate':gates[assigned]}
    (HERE/'public_compact.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(gates),flush=True)
if __name__=='__main__':main()
