"""Engineering check of full-training exploratory B_RBF adapter only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,time,resource
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
import hybrid_circuit_model as h
import latent_kernel as l
from mbcfet_kit.compact import ids,idvg,idvd,cvg,VDD
HERE=Path(__file__).resolve().parent
POS=np.r_[29:36,37:58]
def need(x,msg):
    if not bool(x):raise RuntimeError(msg)
def geom(d):
    return {k:d[k].to_numpy(float) for k in h.b.GEO}
def curves(cp):
    f=np.concatenate([np.log10(idvg(cp,.05)),np.log10(idvg(cp,VDD)),idvd(cp,VDD/2),idvd(cp,VDD),cvg(cp)],axis=1)
    need(np.all(np.isfinite(f)) and np.all(f[:,[28,36]]==0.) and np.all(f[:,POS]>0),'invalid curve contract')
    return f
def close(a,b):
    need(a.shape==b.shape,'shape mismatch')
    return float(np.max(np.abs(a-b)))
def parity(f,g):
    e={'log_max_abs':close(f[:,:28],g[:,:28]),'positive_max_relative':float(np.max(abs(f[:,POS]-g[:,POS])/g[:,POS])),
       'bitwise':bool(np.array_equal(f,g))}
    need(e['log_max_abs']<1e-10 and e['positive_max_relative']<1e-9,'curve parity mismatch')
    return e
def cp_parity(a,b):
    e=max(float(np.max(np.abs(a[k]-b[k])/np.maximum(np.abs(b[k]),1e-300))) for k in h.b.CP_KEYS)
    need(e<1e-9,'compact parameter parity mismatch');return e
def timed(fn,repeat=3):
    ts=[]
    for _ in range(repeat):
        t=time.perf_counter();val=fn();ts.append(time.perf_counter()-t)
    return val,float(np.median(ts))
def rejects(f):
    try:f()
    except ValueError:return True
    return False
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'hybrid_adapter_check_aggregate.json');args=p.parse_args()
    t=time.perf_counter();m=h.fit_model();fit_seconds=time.perf_counter()-t
    out={'scope':'engineering resubstitution/batching only; no hidden/test or candidate choice',
         'source_sha256':hashlib.sha256((HERE/'hybrid_circuit_model.py').read_bytes()).hexdigest(),
         'fit_seconds':fit_seconds,'kernel_diag':m.kernel_diag,'cross_kernel_block_bytes':h.CROSS_CHUNK*1200*8,'polarity':{}}
    for pol in 'np':
        d=pd.read_csv(h.b.KIT/'data'/f'device_train_{pol}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and len(cols)==58,'train schema')
        g=geom(d)
        B,tB=timed(lambda:h.b.SmoothLeakageCircuitModel.__call__(m,g,pol))
        H,tH=timed(lambda:m(g,pol))
        six=all(np.array_equal(H[k],B[k]) for k in H if k!='Vt0');need(six,'non-Vt CP changed')
        fB=curves(B);fH=curves(H)
        # Independent original held experiment function evaluated on whole
        # training fold itself, as a resubstitution implementation reference.
        ref,diag,err=l.fit(d,d,cols);need(not err and len(ref)==2,'independent reference inverse failed')
        sh=m.m[pol][-1]
        refB=l.r.decode(ref['B'][0],d.W.to_numpy(),sh)
        refH=l.r.decode(ref['B_RBF'][0],d.W.to_numpy(),sh)
        met={'rows':len(d),'other_CPs_bitwise_equal':six,
             'reference_B_CP_max_relative':cp_parity(B,refB),'reference_hybrid_CP_max_relative':cp_parity(H,refH),
             'reference_B_curve_parity':parity(fB,ref['B'][1]),'reference_hybrid_curve_parity':parity(fH,ref['B_RBF'][1]),
             'train_compatibility':{'B':l.compatibility(fB),'B_RBF':l.compatibility(fH)},
             'median_1200_B_call_seconds':tB,'median_1200_hybrid_call_seconds':tH,'time_ratio':tH/tB}
        for arm,f in [('B',fB),('B_RBF',fH)]:
            q=l.r.per_errors(d[cols].to_numpy(),f)
            met[arm+'_train_curve']={'IV':float(q[0].mean()),'CV':float(q[1].mean()),'composite':float(q[2].mean()),'p95_Ioff':float(np.quantile(q[3],.95))}
        rev=m({k:v[::-1] for k,v in g.items()},pol)
        met['reversed_batch_CP_max_relative']=cp_parity(H,{k:v[::-1] for k,v in rev.items()})
        pick=np.array([0,600,1199]);one=[m({k:v[[i]] for k,v in g.items()},pol) for i in pick]
        met['single_row_CP_max_relative']=cp_parity({k:v[pick] for k,v in H.items()},{k:np.concatenate([v[k] for v in one]) for k in H})
        # Cross the fixed chunk boundary using only repeated existing geometry.
        # Compare exact cross-kernel matrix implementation, no new design.
        reps=np.arange(2051)%17
        x=m.m[pol][0].transform(h.b.feature_raw(d.iloc[reps]))
        sx,ell,sol=m.kernel_m[pol]
        expected=np.exp(-cdist(x,sx,'sqeuclidean')/(2*ell**2))@sol
        actual=m.latent_correction(x,pol)
        met['chunk_boundary']={'rows':len(x),'expected_direct_max_abs':close(expected,actual),'bitwise':bool(np.array_equal(expected,actual))}
        need(met['chunk_boundary']['expected_direct_max_abs']<1e-12,'cross chunk computation changed')
        # Broadcast both geometry and deterministic per-point offsets (not MC).
        shape=(2,1025);idx=np.arange(2050)%17
        gd={k:v[idx].reshape(shape) for k,v in g.items()}
        nominal,bench=timed(lambda:m(gd,pol),repeat=1)
        met['broadcast']={'shape':list(nominal['Vt0'].shape),'elapsed_seconds':bench}
        need(nominal['Vt0'].shape==shape,'broadcast shape mismatch')
        ref_repeat={k:v[idx].reshape(shape) for k,v in H.items()}
        met['broadcast']['CP_max_relative']=cp_parity(nominal,ref_repeat)
        dv=np.full(shape,.01);zv=np.full(shape,.2)
        shifted=m(gd,pol,{'dVt':dv,'zvt':zv})
        per=2*h.b.NSH*(gd['W']+gd['Tsh'])
        exp=nominal['Vt0']+dv+zv*m.avt[pol]/np.sqrt(per*gd['Lg']*1e-6)
        need(np.array_equal(shifted['Vt0'],exp) and all(np.array_equal(shifted[k],nominal[k]) for k in nominal if k!='Vt0'),'post inverse Vt shift changed other CP')
        met['shift_order_exact']=True
        sample={k:v[:9] for k,v in g.items()}
        pert={'dLg':.01,'dTsh':-.01,'dW':.01,'dTis':.01}
        Hp=m(sample,pol,pert);Bp=h.b.SmoothLeakageCircuitModel.__call__(m,sample,pol,pert)
        met['deterministic_geometry_shift_other_CP_equal']=all(np.array_equal(Hp[k],Bp[k]) for k in Hp if k!='Vt0')
        need(met['deterministic_geometry_shift_other_CP_equal'],'geometry shift changed other CP versus B')
        met['negative_tests']={'unknown_variation':rejects(lambda:m(sample,pol,{'bogus':0.})),
            'nonfinite_offset':rejects(lambda:m(sample,pol,{'dVt':float('nan')})),
            'empty':rejects(lambda:m({k:v[:0] for k,v in sample.items()},pol)),
            'nonpositive_log_geometry':rejects(lambda:m(dict(sample,Lg=0.),pol))}
        need(all(met['negative_tests'].values()),'negative guard failed')
        out['polarity'][pol]=met
        print(pol,json.dumps(met,allow_nan=False),flush=True)
    out['peak_process_maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['elapsed_seconds']=time.perf_counter()-t
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
