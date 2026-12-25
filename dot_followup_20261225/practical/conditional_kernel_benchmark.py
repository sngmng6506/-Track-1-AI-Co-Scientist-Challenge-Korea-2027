"""Frozen risk integration acceleration comparison (no candidate output)."""
import sys,time,types,hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import smooth_leakage_circuit_model as sm
from fast_intrinsic_inverse import intrinsic_inverse
ts=time.perf_counter();adapter=sm.fit_model('kit_area');fit_s=time.perf_counter()-ts
real=sys.modules.get('circuit_model');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:adapter;sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_bytes();ns={'__name__':'benchmark_only','__file__':str(P/'conditional_logic.py')}
try:exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
finally:
    if real is not None:sys.modules['circuit_model']=real
    else:sys.modules.pop('circuit_model',None)
qmc=ns['qmc'];c=ns['c'];keys=ns['keys'];bounds=ns['bounds'];x=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1]);x=x[c.process_ok({k:x[:,keys.index(k)] for k in keys if k not in ('Wn','Wp')})][:24];assert len(x)==24
V=np.full(24,.375);exact=sm.invert_cp
summary={'source_sha256':hashlib.sha256(src).hexdigest(),'adapter_sha256':hashlib.sha256((P/'smooth_leakage_circuit_model.py').read_bytes()).hexdigest(),'fast_sha256':hashlib.sha256((P/'fast_intrinsic_inverse.py').read_bytes()).hexdigest(),'shapes':24,'Vth0':.375,'fit_s':fit_s,'target':ns['delta'],'checks':{}}
try:
    for name in ('q256','q1024'):
        Z=ns[name];vals={};diag={}
        for tag,fn in [('nested',exact),('intrinsic',intrinsic_inverse)]:
            captured=[]
            def wrapped(cp,z):
                t0=time.perf_counter();vt,err=fn(cp,z);captured.append({'target':np.asarray(z).copy(),'vt':np.asarray(vt).copy(),'error':float(err),'elapsed':time.perf_counter()-t0});return vt,err
            sm.invert_cp=wrapped;t0=time.perf_counter();risk=ns['risk'](x,V,Z);elapsed=time.perf_counter()-t0
            assert np.isfinite(risk).all() and np.all((risk>=0)&(risk<=1));assert len(captured)==2 and all(len(k['vt'])==24*len(Z) for k in captured)
            vals[tag]=(risk,captured);diag[tag]={'wall_seconds':elapsed,'inversion_seconds':sum(x['elapsed'] for x in captured),'closure_max_decades':max(x['error'] for x in captured),'inverse_rows':sum(len(x['vt']) for x in captured),'risk_min':float(risk.min()),'risk_max':float(risk.max()),'threshold_passes':int(np.sum(risk<=ns['delta'])),'nearest_threshold_distance':float(np.min(np.abs(risk-ns['delta'])))}
        a,ra=vals['nested'];b,rb=vals['intrinsic'];assert all(np.array_equal(v['target'],w['target']) for v,w in zip(ra,rb))
        diag['comparison']={'wall_speedup':diag['nested']['wall_seconds']/diag['intrinsic']['wall_seconds'],'inverse_speedup':diag['nested']['inversion_seconds']/diag['intrinsic']['inversion_seconds'],'risk_abs_max':float(np.max(np.abs(a-b))),'risk_abs_mean':float(np.mean(np.abs(a-b))),'risk_abs_delta_over_target':float(np.max(np.abs(a-b)))/ns['delta'],'threshold_status_mismatch':int(np.sum((a<=ns['delta'])!=(b<=ns['delta']))),'max_Vt0_abs_V':max(float(np.max(np.abs(v['vt']-w['vt']))) for v,w in zip(ra,rb)),'all_targets_bitwise_equal':True};summary['checks'][name]=diag;print(name,json.dumps(diag),flush=True)
    summary['status']='COMPLETE'
except Exception as e:summary['status']='HOLD';summary['failure']=str(e);print('HOLD',repr(e),flush=True)
finally:sm.invert_cp=exact
print('AGGREGATE',json.dumps(summary),flush=True)
(P/'conditional_kernel_benchmark_aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
