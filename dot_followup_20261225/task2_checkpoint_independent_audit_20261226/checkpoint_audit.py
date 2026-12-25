"""Original Task1 checkpoint-only independent Task2 root and fingerprint audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys, hashlib, json, builtins,io
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'task2_export_audit_20261226'),str(ROOT/'delivery'),str(ROOT/'latent_kernel'),str(ROOT/'task1_vt_offset'),str(ROOT/'practical')]
import audit as independent
import frozen_b_task1 as bck
import hybrid_checkpoint_export as hck
import offset_checkpoint_export as ock
from smooth_leakage_circuit_model import SmoothLeakageCircuitModel
from hybrid_circuit_model import HybridCircuitModel
from offset_circuit_model import OffsetCircuitModel
SCHEMA=independent.SCHEMA
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(ROOT/'task2_export_audit_20261226/audit.py')=='021abed8aa587f08fb6da944e3b64d8111629b16ff579fdf164868cc29f08ad0'
fit_calls=0
poly_calls=0
blocked_reads=0
def is_data(p):
    return isinstance(p,(str,bytes,os.PathLike)) and ('train' in os.fsdecode(p).lower() or 'mc_' in Path(os.fsdecode(p)).name.lower()) and Path(os.fsdecode(p)).suffix.lower()=='.csv'
def guarded_open(old):
    def f(p,*a,**kw):
        global blocked_reads
        if is_data(p):
            blocked_reads+=1
            raise RuntimeError('training or MC observation read blocked')
        return old(p,*a,**kw)
    return f
def forbidden_fit(*a,**kw):
    global fit_calls
    fit_calls+=1
    raise RuntimeError('learner fit or model constructor is forbidden')
old_polyfit=PolynomialFeatures.fit
def guarded_polyfit(self,X,y=None):
    global poly_calls
    x=np.asarray(X)
    assert x.shape==(1,8) and np.array_equal(x,np.zeros_like(x)) and y is None,'dummy deterministic basis only'
    poly_calls+=1
    return old_polyfit(self,X,y)
# Guard both learned estimators and any original model initializer.
Ridge.fit=forbidden_fit;StandardScaler.fit=forbidden_fit
PolynomialFeatures.fit=guarded_polyfit
SmoothLeakageCircuitModel.__init__=forbidden_fit
HybridCircuitModel.__init__=forbidden_fit
OffsetCircuitModel.__init__=forbidden_fit
pd.read_csv=guarded_open(pd.read_csv)
builtins.open=guarded_open(builtins.open);io.open=guarded_open(io.open)
def model_arrays(m):
    # Independently reconstruct semantic base arrays from loaded model attributes.
    a={}
    for p in 'np':
      sx,poly,sp,sy,mdl,shares=m.m[p]
      sio,lmio=m.off_m[p]
      for key,sc in [('sx',sx),('sp',sp),('sy',sy),('sio',sio)]:
        for k in ['mean','scale','var']:a[f'{p}_{key}_{k}']=np.asarray(getattr(sc,k+'_'),dtype=np.float64)
      for key,rd in [('mdl',mdl),('lmio',lmio)]:
        for k in ['coef','intercept']:a[f'{p}_{key}_{k}']=np.asarray(getattr(rd,k+'_'),dtype=np.float64)
      a[f'{p}_power']=np.asarray(poly.powers_,dtype=np.int64);a[f'{p}_shares']=np.asarray(shares,dtype=np.float64)
    return a
def read_arrays(path):
    with np.load(path,allow_pickle=False) as z:
        a={k:z[k].copy() for k in z.files if k not in ['metadata_json','array_sha256']};meta=json.loads(str(z['metadata_json'].item()));digest=str(z['array_sha256'].item())
    assert bck.canonical_digest(a)==digest
    return a,meta,digest
def array_parity(a,b):
    assert set(a)==set(b)
    assert all(a[k].dtype==b[k].dtype and np.array_equal(a[k],b[k])for k in a)
    return len(a)
def get(k):
    if k=='B': path=ROOT/'delivery/artifacts';BASE='frozen_b_checkpoint.npz';kern=None;csv='alternate_b_task1_curves.csv'
    elif k=='B_RBF':path=ROOT/'latent_kernel/checkpoint_private';BASE=hck.BASE_NAME;kern=hck.KERNEL_NAME;csv=hck.CURVES_NAME
    else:path=ROOT/'task1_vt_offset/checkpoint_private';BASE=ock.BASE_NAME;kern=ock.OFFSET_NAME;csv=ock.CURVES_NAME
    f=json.loads((path/'fit_and_check.json').read_text());e=json.loads((path/'export_only.json').read_text())
    assert sha(path/csv)==f['task1']['sha256']==e['task1']['sha256']
    base=path/BASE; ba,bm,digest=read_arrays(base)
    if k=='B':
      assert sha(base)==f['checkpoint_sha256']==e['checkpoint_sha256'] and digest==f['canonical_array_sha256']==e['canonical_array_sha256']
      m,meta,bg=bck.load_checkpoint(base)
      assert bg==digest and meta==bm==f['meta']
      nker=0
    else:
      pfx='kernel' if k=='B_RBF' else 'offset'
      assert f['digests']==e['digests']
      assert sha(base)==f['digests']['base_file_sha256'] and digest==f['digests']['base_array_sha256']
      ka,km,kd=read_arrays(path/kern)
      assert sha(path/kern)==f['digests'][pfx+'_file_sha256'] and kd==f['digests'][pfx+'_array_sha256']
      m,meta,d=(hck.load(path)if k=='B_RBF'else ock.load(path))
      assert d==f['digests']==e['digests'] and km==meta==f['metadata'] and km['train_sha256']==bm['train_sha256']
      arr={}
      for pol in 'np':
        if k=='B_RBF':
            x,ell,sol=m.kernel_m[pol]
            for name,val in [('x',x),('ell',ell),('sol',sol)]:arr[f'{pol}_{name}']=np.asarray(val,dtype=np.float64)
        else:
            sc,rd,x,ell,sol=m.offset_m[pol]
            for name,val in [('x',x),('ell',ell),('sol',sol)]+[(n,getattr(sc,n+'_'))for n in ['mean','scale','var']]+[(n,getattr(rd,n+'_'))for n in ['coef','intercept']]:
                arr[f'{pol}_{name}']=np.asarray(val,dtype=np.float64)
      nker=array_parity(arr,ka);assert bck.canonical_digest(arr)==kd
    aa=model_arrays(m)
    nbase=array_parity(aa,ba);assert bck.canonical_digest(aa)==digest
    assert sha(base)==json.loads((ROOT/'delivery/artifacts'/'fit_and_check.json').read_text())['checkpoint_sha256']
    return m,dict(original_Task1_receipt_file_sha_exact=True,original_Task1_array_sha_exact=True,original_Task1_CSV_sha_exact=True,stored_training_provenance_exact=True,loaded_base_arrays_exact=nbase,loaded_extra_kernel_arrays_exact=nker,shared_base_B_exact=True)
def rows_diff(a,b):
    assert a.columns.tolist()==b.columns.tolist()==SCHEMA
    assert a[['rank','knob']].equals(b[['rank','knob']])
    d=np.abs(a[SCHEMA[2:]].to_numpy()-b[SCHEMA[2:]].to_numpy())
    assert np.isfinite(d).all() and d.max()<1e-8
    return float(d.max())
def calculate(k):
    m,provenance=get(k)
    summary,rows,checks=independent.arm(lambda:m)
    assert summary['numerical_pass']==7 and summary['nominal_range_pass']==6 and [q['knob']for q in checks if not q['in_nominal']]==['Tsh']
    table=pd.DataFrame(rows)[SCHEMA]
    b=pd.read_csv(ROOT/'frozen_task2_delivery_20261226'/f'TASK2_{k}_PRIVATE_DIAGNOSTIC_NOT_SUBMISSION.csv',float_precision='round_trip')
    dd=rows_diff(table,b)
    prev={c['knob']:c for c in json.loads((ROOT/'frozen_task2_delivery_20261226'/f'TASK2_{k}_PRIVATE_DIAGNOSTIC_CHECKS.json').read_text())['rows']}
    rank_error=max(abs(c['root']-prev[c['knob']]['root'])for c in checks)
    assert rank_error<1e-12
    old=json.loads((ROOT/'task2_vt_offset/aggregate.json').read_text())['models'][k]
    errors=[abs(summary[f]-old[f])for f in ['numerical_pass','nominal_range_pass','max_abs_self_leak_pct','max_abs_bisection_delta_pp','max_grid_log_leak_diff']]
    for name in ['out_of_nominal_V','endpoint_leak_pct']:errors.append(abs(summary['outside_nominal'][0][name]-old['outside_nominal'][0][name]))
    assert max(errors)<1e-8
    table.to_csv(HERE/f'PRIVATE_{k}_TASK2_CHECKPOINT_NOT_SUBMISSION.csv',index=False,float_format='%.17g')
    (HERE/f'PRIVATE_{k}_ROOTS.json').write_text(json.dumps(checks,indent=2,allow_nan=False))
    return {'provenance':provenance,'summary':summary,'old_refit_max_abs_field_pp':dd,'old_refit_max_abs_root_V':rank_error,'old_archive_max_numeric_abs_difference':max(errors),'csv_rank_and_label_exact':True}
def main():
    # Multiple model evals but no data load/learner fit. Preserve guard counters.
    out={k:calculate(k)for k in ('B','B_RBF','offset_RBF')}
    assert fit_calls==blocked_reads==0 and poly_calls==6
    agg={'scope':'Independent physical formula/TOMS748 Task2 checkpoint-only audit. Diagnostics only not submission; no training/MC observation reads or refit, no adoption/hidden score.', 'guards':dict(learner_fit_attempts=fit_calls,blocked_observation_read_attempts=blocked_reads,deterministic_zero_basis_setup_calls=poly_calls), 'arms':out, 'lock_sha256':sha(HERE/'LOCK.md'),'code_sha256':sha(Path(__file__))}
    (HERE/'aggregate.json').write_text(json.dumps(agg,indent=2,allow_nan=False)+'\n')
    print(json.dumps(agg,indent=2,allow_nan=False))
if __name__=='__main__':main()
