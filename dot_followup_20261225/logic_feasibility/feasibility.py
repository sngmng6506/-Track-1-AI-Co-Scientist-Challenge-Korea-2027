"""Fixed new high-workfunction model-only risk feasibility screen."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical'
sys.path[:0]=[str(P),str(HERE.parent/'task1_vt_offset')]
import offset_circuit_model as om
def main():
    model=om.fit_model('kit_area');src=P/'conditional_logic.py';assert hashlib.sha256(src.read_bytes()).hexdigest()=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286'
    old=sys.modules.get('circuit_model');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:model;sys.modules['circuit_model']=shim
    ns={'__name__':'max_workfunction','__file__':str(src)}
    try:exec(compile(src.read_bytes(),str(src),'exec'),ns)
    finally:
        if old is None:sys.modules.pop('circuit_model',None)
        else:sys.modules['circuit_model']=old
    c=ns['c'];keys=ns['keys'];bounds=ns['bounds'];shape=ns['qmc'].scale(ns['qmc'].Sobol(len(keys),scramble=True,seed=271240).random_base2(9),bounds[:,0],bounds[:,1])
    shape=shape[c.process_ok({k:shape[:,i]for i,k in enumerate(keys)if k not in ('Wn','Wp')})]
    v=np.full(len(shape),.50);t=time.monotonic();S=ns['support'](shape);D=ns['delay'](shape,v);ns['leakcap']=3e-9/1.35
    # Track model-range failures as an invalid block rather than silently modifying shapes.
    try:R=ns['risk'](shape,v,ns['q1024']);ns['leakcap']=3e-9;raw=ns['risk'](shape,v,ns['q1024'])
    except ValueError as e:
        out={'status':'HOLD_INVALID_POOL','legal_rows':len(shape),'error':str(e)};(HERE/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out);return
    classes={}
    for name,sup,dlim in [('A',.75,6.60),('B',.35,6.85)]:
        keep=S<=sup;st=keep&(R<=ns['delta']);r=keep&(raw<=.01)
        classes[name]={'support_count':int(keep.sum()),'q1024_stress_pass':int(st.sum()),'q1024_raw_pass':int(r.sum()),'q1024_stress_and_speed_pass':int((st&(D<=dlim)).sum()),
                       'best_stress_delay_ps':float(D[st].min())if st.any()else None,'best_raw_delay_ps':float(D[r].min())if r.any()else None,
                       'minimum_stress_risk':float(R[keep].min())if keep.any()else None}
    pick=[]
    for sup,n in [(.75,16),(.35,8)]:
        ix=np.flatnonzero((S<=sup)&(R<=.0008));pick.extend(ix[np.argsort(D[ix],kind='stable')[:n]])
    I=np.unique(pick);fine={}
    if len(I):
        q=ns['norm_sob'](12,271208);shapeI=shape[I];vI=v[I]
        for name,cap in [('stressed',3e-9/1.35),('raw',3e-9),('scenario',2.645e-9)]:
            ns['leakcap']=cap;fine[name]=ns['risk'](shapeI,vI,q)
        for name,sup,dlim in [('A',.75,6.60),('B',.35,6.85)]:
            m=S[I]<=sup;stable=m&(fine['stressed']<=ns['delta'])&(R[I]<=ns['delta'])
            classes[name].update(independent_stress_pass=int(stable.sum()),independent_strict_joint=int((stable&(D[I]<=dlim)).sum()),independent_best_stress_delay_ps=float(D[I][stable].min())if stable.any()else None,independent_raw_pass=int((m&(fine['raw']<=.01)).sum()),scenario_pass=int((m&(fine['scenario']<=.01)).sum()))
    else:
        for c0 in classes.values():c0.update(independent_stress_pass=0,independent_strict_joint=0,independent_best_stress_delay_ps=None,independent_raw_pass=0,scenario_pass=0)
    out={'status':'COMPLETE','scope':'fixed .5 V fresh legal shapes; model-conditional only','legal_shapes':len(shape),'selected_for_fine':len(I),'classes':classes,'elapsed_s':time.monotonic()-t}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
