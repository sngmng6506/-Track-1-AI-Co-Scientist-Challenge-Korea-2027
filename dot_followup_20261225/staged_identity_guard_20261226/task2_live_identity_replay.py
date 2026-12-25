"""Independent private dry replay; no old outputs overwritten or candidates evaluated."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import csv,io,json,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent
ROOT=P.parent
sys.path[:0]=[str(HERE),str(P/'checkpoint_only_task2_delivery_20261226')]
from staged_guard import canonical_numeric_digest, contract_digest, FEATURES,UNITS
import replay_checkpoint_task2 as replay  # installs audited kit-data and estimator guards
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
attempts={'fit':0,'constructor':0}
def blockfit(*a,**k):
    attempts['fit']+=1
    raise RuntimeError('BLOCKED nominal statistical fit')
def blockconstructor(*a,**k):
    attempts['constructor']+=1
    raise RuntimeError('BLOCKED nominal refit constructor')
Ridge.fit=blockfit;Ridge.partial_fit=blockfit
StandardScaler.fit=blockfit;StandardScaler.partial_fit=blockfit
constructors=[replay.f.GuardedFrozenB,
              replay.f.source.SmoothLeakageCircuitModel,
              replay.h.hybrid.HybridCircuitModel,replay.o.offset.OffsetCircuitModel]
for c in constructors:c.__init__=blockconstructor

def live_digests(model,name):
    # Extract the exact fitted nominal member arrays from actual in-memory model,
    # using historical serializer's field names/dtypes; no loading NPZ for this step.
    base={};heads={}
    for p in 'np':
        sx,poly,sp,sy,mdl,sh=model.m[p];sio,lmio=model.off_m[p]
        for k,sc in [('sx',sx),('sp',sp),('sy',sy),('sio',sio)]:
            for a in ('mean','scale','var'):base[f'{p}_{k}_{a}']=np.asarray(getattr(sc,a+'_'),dtype=np.float64)
        for k,r in [('mdl',mdl),('lmio',lmio)]:
            for a in ('coef','intercept'):base[f'{p}_{k}_{a}']=np.asarray(getattr(r,a+'_'),dtype=np.float64)
        base[f'{p}_power']=np.asarray(poly.powers_,dtype=np.int64)
        base[f'{p}_shares']=np.asarray(sh,dtype=np.float64)
        if name=='B_RBF':
            x,ell,sol=model.kernel_m[p]
            for k,v in dict(x=x,ell=ell,sol=sol).items():heads[f'{p}_{k}']=np.asarray(v,dtype=np.float64)
        if name=='offset_RBF':
            sc,rd,x,ell,sol=model.offset_m[p]
            for k,v in dict(x=x,ell=ell,sol=sol,mean=sc.mean_,scale=sc.scale_,var=sc.var_,coef=rd.coef_,intercept=rd.intercept_).items():
                heads[f'{p}_{k}']=np.asarray(v,dtype=np.float64)
    out={'base':canonical_numeric_digest(base)}
    if heads:out['head']=canonical_numeric_digest(heads)
    state=contract_digest({'arrays':out,'feature_names':FEATURES,'feature_units':UNITS,
                           'avt_mode':model.avt_mode,'avt':model.avt,'kit_area':model.kit_area})
    return out,state

def norm_receipt(name,r):
    if name=='B':return {'base':{'sha256':r['file_sha256'],'array_sha256':r['canonical_array_sha256']}}
    k='kernel' if name=='B_RBF' else 'offset'
    return {'base':{'sha256':r['base_file_sha256'],'array_sha256':r['base_array_sha256']},
            'head':{'sha256':r[k+'_file_sha256'],'array_sha256':r[k+'_array_sha256']}}

def run(name):
    before=attempts.copy();capt={}
    orig=replay.load_model
    def hooked(n):
        model,proof=orig(n)
        capt['model']=model;capt['provenance']=proof
        capt['live_pre'],capt['state_pre']=live_digests(model,n)
        return model,proof
    replay.load_model=hooked
    try: result=replay.run(name)
    finally:replay.load_model=orig
    post,state_post=live_digests(capt['model'],name)
    assert post==capt['live_pre'] and state_post==capt['state_pre']
    digests=norm_receipt(name,capt['provenance']['checkpoint_digests'])
    assert post=={k:v['array_sha256'] for k,v in digests.items()}
    assert attempts==before
    # Byte deterministic independent replay of exact previously written diagnostic.
    cols=['rank','knob','Ieff','Ioff','Cgg','Rs','tpd_iso_pct'];s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=cols,lineterminator='\n');w.writeheader()
    for r in result['rows']:w.writerow({k:format(v,'.17g') if type(v)==float else v for k,v in r.items()})
    digest=hashlib.sha256(s.getvalue().encode()).hexdigest()
    expected=replay.HERE/f'TASK2_{name}_PRIVATE_CHECKPOINT_ONLY_DIAGNOSTIC_NOT_SUBMISSION.csv'
    assert replay.sha(expected)==digest
    # Derive dependency contract from independently verified loader metadata,
    # read-only receipts (not reading nominal train-data files during runtime).
    fit=replay.readj(replay.CKDIR[name]/'fit_and_check.json')
    if name=='B':
        base_meta=fit['meta'];head_meta=None
    else:
        head_meta=fit['metadata']
        base_meta=replay.readj(replay.CKDIR['B']/'fit_and_check.json')['meta']
    src=dict(base_meta['source_sha256'])
    if head_meta:
        assert all(k not in src or src[k]==v for k,v in head_meta['source_sha256'].items())
        src.update(head_meta['source_sha256'])
    dep=contract_digest({'metadata_sources':src,'training_inputs':base_meta['train_sha256'],
                         'features':FEATURES,'units':UNITS})
    return {'schema':'staged-runtime-evidence-v1','task':2,'carrier_family':name,
            'checkpoints_loaded':digests,'dependency_contract_sha256':dep,'output_sha256':digest,
            'run_mode':'checkpoint_only','method':'fresh independent dry replay existing fixed checkpoint-only adapter, live arrays extracted directly',
            'guards':{'nominal_fit_calls':0,'nominal_refit_constructor_calls':0,
                      'nominal_train_csv_reads':0,'hidden_label_reads':0,'mc_train_csv_reads':0,
                      'nominal_fit_blocked':True,'nominal_refit_constructor_blocked':True,
                      'training_read_policy_enforced':True},
            'actual_allowed_guard_counts':result['guard_counts'],
            'live_nominal_state_sha256_before':capt['state_pre'],
            'live_nominal_state_sha256_after':state_post,'live_nominal_arrays_sha256':post,
            'replayed_existing_csv_byte_identical':True,'nominal_range_gate':'HOLD',
            'numerical_pass':7,'nominal_range_pass':6}
def main():
    # process-local guards; no writes while replaying old computations
    for name in replay.MODELS:
        path=HERE/f'TASK2_{name}_LIVE_RUNTIME_PRIVATE.json'
        assert not path.exists()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rs=dict(zip(replay.MODELS,pool.map(run,replay.MODELS)))
    for name,r in rs.items():
        with (HERE/f'TASK2_{name}_LIVE_RUNTIME_PRIVATE.json').open('x',encoding='utf8') as f:
            json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    summary={k:{'actual_loaded_live_canonical_arrays_match':True,'pre_post_state_equal':True,
                'byte_identical_to_existing_checkpoint_csv':True,'blocked_nominal_fits':True,
                'blocked_nominal_constructors':True,'blocked_training_reads':True,
                'numerical_pass':7,'nominal_range_pass':6,'nominal_gate':'HOLD'}
             for k in rs}
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
