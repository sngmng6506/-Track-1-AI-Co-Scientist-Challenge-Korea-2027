"""Fixed previously evaluated panel, no new design search."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import ast,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc,norm
from engine import cache,risks_cached,KEYS,c,G,offset_circuit_model
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';SRC=P/'conditional_logic.py'
CAPS=np.array([1,1.5,3/1.35,2.5,2.645,3,3.5,4])*1e-9
SIG=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
def need(x,msg):
    if not bool(x):raise ValueError(msg)
def frozen_panel():
    bbox=np.array([c.BOUNDS[k if k not in ('Wn','Wp') else 'W'] for k in KEYS])
    shape=qmc.scale(qmc.Sobol(len(KEYS),scramble=True,seed=271204).random_base2(7),bbox[:,0],bbox[:,1])
    shape=shape[c.process_ok({k:shape[:,i]for i,k in enumerate(KEYS) if k not in ('Wn','Wp')})]
    need(len(shape)==125,'locked geometry count')
    points=json.loads((HERE.parent/'rare'/'private_points.json').read_text());need(len(points)==6,'frozen points')
    X=np.vstack([shape[r['index']]for r in points]);V=np.array([r['Vth0']for r in points])
    ref=dict(c.SPEC['reference_device']);ref.update({k:c.SPEC['reference_logic'][k]for k in ('Vth0','Wn','Wp')})
    X=np.vstack((X,np.array([ref[k]for k in KEYS])));V=np.r_[V,ref['Vth0']]
    return X,V
def legacy(model):
    text=SRC.read_text();need(hashlib.sha256(text.encode()).hexdigest()=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286','locked source hash')
    tree=ast.parse(text);names={'shape_dict','cond_batch'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in names]
    ns={'np':np,'c':c,'keys':KEYS,'ndtr':ndtr,'G':G,'model':model,'leakcap':3e-9}
    exec(compile(tree,str(SRC),'exec'),ns)
    return ns
def main():
    quick='--quick' in sys.argv
    X,V=frozen_panel();model=offset_circuit_model.fit_model('kit_area')
    ns=legacy(model)
    out={}
    for q,seed in [(1024,271207),(4096,271208)][:1 if quick else 2]:
        Z=norm.ppf(qmc.Sobol(5,scramble=True,seed=seed).random_base2(int(np.log2(q))))*SIG
        caps=CAPS if not quick else CAPS[[2,5]]
        timings={}
        t=time.perf_counter();cc=cache(model,X,V,Z);timings['cache_seconds']=time.perf_counter()-t
        t=time.perf_counter();baseline=np.stack([risks_cached(cc,a,False)for a in caps]);timings['cached_legacy_seconds']=time.perf_counter()-t
        d={};t=time.perf_counter();fast=np.stack([risks_cached(cc,a,True,d)for a in caps]);timings['cached_fast_seconds']=time.perf_counter()-t
        t=time.perf_counter();old=[]
        for a in caps:
            ns['leakcap']=a;old.append(ns['cond_batch'](X,V,Z))
        old=np.stack(old);timings['original_repeated_full_seconds']=time.perf_counter()-t
        max_cache=float(np.max(np.abs(old-baseline)));max_fast=float(np.max(np.abs(old-fast)))
        need(max_cache<=1e-12 and max_fast<=1e-12,'parity failure')
        need(np.all(np.diff(fast,axis=0)<=1e-12),'cap monotonic')
        flips={str(v):int(np.sum((old<=v)!=(fast<=v)))for v in (.01,.001090908,.0007,.0008)}
        need(not any(flips.values()),'numerical decision flips')
        # Raw/stressed original immutable aggregate parity for six.
        prior=json.loads((HERE.parent/'vt_offset_transfer'/'six_aggregate.json').read_text())['summary']['offset']
        j=0 if q==1024 else 1
        for tag,a,limit in [('raw',3e-9,.01),('stressed',3e-9/1.35,.001090908)]:
            selected=fast[np.argmin(abs(caps-a)),:6]
            need(int((selected<=limit).sum())==prior['risk'][tag]['pass_by_resolution'][j], 'prior pass count')
            if q==4096:
               need(np.allclose([selected.min(),selected.max()],[prior['risk'][tag]['minimum_q4096'],prior['risk'][tag]['maximum_q4096']],rtol=1e-10,atol=1e-12),'prior six extrema')
        out[str(q)]={'count_fixed_shapes':len(X),'count_caps':len(caps),'max_abs_cache_legacy_vs_original':max_cache,'max_abs_fast_vs_original':max_fast,'decision_flips':flips,
                     'monotonic_by_cap':True,'old_six_fingerprint':True,'root_inversion_diagnostics':d,'timing':timings,
                     'cached_solver_speedup':timings['cached_legacy_seconds']/timings['cached_fast_seconds'],
                     'end_to_end_multi_cap_speedup':timings['original_repeated_full_seconds']/(timings['cache_seconds']+timings['cached_fast_seconds'])}
        print(q,json.dumps(out[str(q)]),flush=True)
    res={'scope':'model-only repeated cap computational parity; old six and official reference only, no candidate search','caps_nA':[float(a*1e9)for a in caps],'results':out}
    if not quick:
      (HERE/'aggregate.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
