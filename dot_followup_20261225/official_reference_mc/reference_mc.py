"""Fixed reference helper MC sensitivity, no independent true simulator."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'practical'),str(P/'latent_kernel'),str(P/'task1_vt_offset')]
import smooth_leakage_circuit_model as b
import hybrid_circuit_model as h
import offset_circuit_model as o
from mbcfet_kit import SPEC,logic_mc,CP_KEYS,process_ok
from mbcfet_kit.variation import MC_MAX
SEEDS=tuple(range(271230,271238));N=2000;CAP=3e-9

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def desc(a):
    a=np.asarray(a,float);return {'min':float(a.min()),'mean':float(a.mean()),'max':float(a.max())}

def run(model,d,wn,wp,seed):
    checks={'n':None,'p':None}
    def wrapped(geom,pol,var):
        if checks[pol] is not None:raise ValueError('unexpected repeated device call')
        cp=model(geom,pol,var)
        valid=np.ones(N,dtype=bool)
        for k in CP_KEYS:
            a=np.asarray(cp[k]);assert a.shape==(N,)
            valid &= np.isfinite(a)&(a>0)
        valid &= cp['n']>1
        if not valid.all(): raise ValueError(f'{pol} invalid compact rows {int((~valid).sum())}')
        shifted={k:np.asarray(geom[k],float)+np.asarray(var.get(b.GEO_SHIFTS[k],0.),float) if k in b.GEO_SHIFTS else np.asarray(geom[k],float) for k in b.GEO}
        outside=np.zeros(N,dtype=bool)
        for k,a in shifted.items():
            lo,hi=SPEC['bounds'][k];outside |= (a<lo)|(a>hi)
        proc=np.broadcast_to(process_ok(shifted),(N,))
        checks[pol]={'valid_cp_rows':int(valid.sum()),'nominal_geometry_box_exit_count':int(outside.sum()),'sample_process_rule_violation_count':int((~proc).sum())}
        return cp
    result=logic_mc(wrapped,d,wn,wp,N,np.random.default_rng(seed))
    assert all(v is not None for v in checks.values())
    for k in ('leak','tpd','cl','energy'):
        z=np.asarray(result[k]);assert z.shape==(N,) and np.isfinite(z).all() and (z>0).all()
    return {'seed':seed,'valid_rows':N,'p99_leak_nA':float(np.quantile(result['leak'],.99)*1e9),'p99_fo3_ps':float(np.quantile(result['tpd'],.99)*1e12),'leak_gt_3nA_count':int((result['leak']>CAP).sum()),'device_checks':checks}

def main():
    ref=SPEC['reference_logic'];d=dict(SPEC['reference_device'],Vth0=float(ref['Vth0']));wn=float(ref['Wn']);wp=float(ref['Wp']);assert MC_MAX==N
    assert 'p99 = 3 nA' in ref['note']
    arms={};timings={}
    for name,make in [('B',b.fit_model),('B_RBF',h.fit_model),('offset_RBF',o.fit_model)]:
        t=time.monotonic();model=make('kit_area');fit_s=time.monotonic()-t;t=time.monotonic()
        results=[]
        for seed in SEEDS:
            try:results.append(run(model,d,wn,wp,seed))
            except Exception as e:
                out={'scope':'participant model only; no actual safety, score, calibration or new design','status':'HOLD_INVALID','arm':name,'seed':seed,'error':str(e)}
                (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2));return
        timings[name]={'fit_seconds':fit_s,'eight_mc_seconds':time.monotonic()-t}
        agg={k:desc([z[k] for z in results]) for k in ('p99_leak_nA','p99_fo3_ps','leak_gt_3nA_count')}
        agg['empirical_p99_leq_3nA_seeds']=sum(z['p99_leak_nA']<=3 for z in results)
        agg['mean_exceedance_fraction']=agg['leak_gt_3nA_count']['mean']/N
        arms[name]={'aggregate':agg,'seeds':results}
        print(name,agg,flush=True)
    for i in range(len(SEEDS)):
        # Same seeds must reproduce exactly common geometry perturbations counts across model arms.
        assert arms['B']['seeds'][i]['device_checks']==arms['B_RBF']['seeds'][i]['device_checks']==arms['offset_RBF']['seeds'][i]['device_checks']
    pair={}
    for arm in ('B_RBF','offset_RBF'):
        refarm='B' if arm=='B_RBF' else 'B_RBF'
        for k in ('p99_leak_nA','p99_fo3_ps','leak_gt_3nA_count'):
            x=np.array([a[k] for a in arms[arm]['seeds']]);y=np.array([a[k] for a in arms[refarm]['seeds']]);pair[arm+'_minus_'+refarm+'_'+k]=desc(x-y)
    result={'scope':'supplied helper participant-model MC on one known official reference; hidden seed calibration and population truth unavailable, no true evaluation or design promotion','status':'COMPLETE','nmc_per_seed_per_arm':N,'predetermined_seeds':list(SEEDS),'model_arms':arms,'paired_seed_difference':pair,'common_geometry_counts_exact':True,'timings_descriptive':timings,'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'model_sources_sha256':{k:sha(Path(v.__file__)) for k,v in [('B',b),('B_RBF',h),('offset',o)]}}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('COMPLETE',flush=True)
if __name__=='__main__':main()
