"""Independent fixed exact/intrinsic hybrid-kernel benchmark; no MC/test/search."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,sys,time,types
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
P=HERE.parent/'practical'
H=HERE.parent/'latent_kernel'
sys.path[:0]=[str(H),str(P)]
import hybrid_circuit_model as hy
from fast_intrinsic_inverse import intrinsic_inverse
from smooth_interval import bounds
from mbcfet_kit.compact import ids,idvg,idvd,cvg,VDD
from root_pilot import IVD,GEO

def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()

def official(cp):return np.column_stack([np.log10(idvg(cp,.05)),np.log10(idvg(cp,VDD)),idvd(cp,VDD/2),idvd(cp,VDD),cvg(cp)])
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)

def run_arm(fn,call):
    cap=[]
    def wrap(cp,z):
        # Shallow dict copy captures references to the original pre-inversion arrays,
        # unaffected by the adapter's replacement of the threshold entry.
        cp0=dict(cp); ts=time.perf_counter(); vt,e=fn(cp,z);dt=time.perf_counter()-ts
        cap.append({'cp0':cp0,'target':z,'vt':vt,'err':float(e),'seconds':dt})
        return vt,e
    original=hy.b.invert_cp
    try:
        hy.b.invert_cp=wrap
        ts=time.perf_counter(); val=call(); wall=time.perf_counter()-ts
    finally:
        hy.b.invert_cp=original
    # Independent closure checks outside the timing window.
    low=[];upper=[];err=[]
    for row in cap:
        cp,z,vt=row['cp0'],row['target'],row['vt']
        lo,hi=bounds(cp,ids,VDD)
        need(len(z)>0 and np.isfinite(z).all() and np.all(lo<z) and np.all(z<hi),'invalid strict log interval')
        need(np.isfinite(vt).all() and np.all(vt>1e-9) and np.all(vt<2.),'invalid strict nominal Vt0')
        E=np.abs(np.log10(ids({**cp,'Vt0':vt},0.,VDD))-z)
        need(np.isfinite(E).all() and np.all(E<1e-5),'independent supplied kit closure failure')
        need(abs(float(E.max())-row['err'])<=1e-14,'reported closure disagrees')
        low.append(float(np.min(z-lo)));upper.append(float(np.min(hi-z)));err.append(float(E.max()))
    out={'wall_seconds':wall,'inverse_seconds':sum(r['seconds'] for r in cap),'inverse_rows':sum(len(r['target']) for r in cap),
         'closure_max_decades':max(err),'minimum_lower_log_margin_decades':min(low),'minimum_upper_log_margin_decades':min(upper)}
    return val,cap,out

def equivalent(a,b):
    need(len(a)==len(b),'inverse batch count mismatch')
    diff=[]
    for l,r in zip(a,b):
        need(np.array_equal(l['target'],r['target']),'log target must be bitwise equal')
        need(set(l['cp0'])==set(r['cp0']),'CP schema mismatch')
        need(all(np.array_equal(l['cp0'][k],r['cp0'][k])for k in l['cp0']),'pre-inverse CP data must be bitwise equal')
        diff.append(float(np.max(np.abs(l['vt']-r['vt']))))
    return {'max_Vt0_abs_V':max(diff),'all_log_targets_bitwise_equal':True,'all_preinverse_CP_bitwise_equal':True}

def memory(rows,train=1200,F=164):
    # Current adapter uses one in-place cdist→RBF tile and a full polynomial
    # floating point matrix. Two feature-sized arrays briefly overlap during
    # scaler transform; kernel tile subsequently coexists with retained X.
    mb=lambda count:float(count*8/(1024**2))
    q=min(rows,hy.CROSS_CHUNK)
    return {'rows_per_polarity_call':rows,'train_support':train,'features':F,'fixed_cross_chunk':hy.CROSS_CHUNK,
            'kernel_tile_MiB':mb(q*train),'unblocked_kernel_MiB':mb(rows*train),
            'single_polynomial_matrix_MiB':mb(rows*F),'two_feature_arrays_MiB':mb(2*rows*F),
            'kernel_plus_retained_X_MiB':mb(q*train+rows*F),
            'training_support_plus_coeff_MiB':mb(train*9),
            'one_float64_inverse_row_array_MiB':mb(rows),
            'scope':'component estimates, not process peaks; CPs/scalers/outputs/work arrays and Python overhead excluded; same cross-kernel/feature space for arms'}

def main():
    fit_t=time.perf_counter(); model=hy.fit_model('kit_area'); fit_seconds=time.perf_counter()-fit_t
    original=hy.b.invert_cp
    funcs={'nested':original,'intrinsic':intrinsic_inverse}
    # Execute exactly fixed risk calculator against already fitted hybrid.
    real=sys.modules.get('circuit_model');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:model;sys.modules['circuit_model']=shim
    src=P/'conditional_logic.py';ns={'__name__':'hybrid_benchmark_only','__file__':str(src)}
    try:exec(compile(src.read_bytes(),str(src),'exec'),ns)
    finally:
        if real is not None:sys.modules['circuit_model']=real
        else:sys.modules.pop('circuit_model',None)
    frames={p:pd.read_csv(hy.b.KIT/'data'/f'device_train_{p}.csv',usecols=['design_id',*GEO])for p in 'np'}
    need(all(len(f)==1200 and f.design_id.is_unique for f in frames.values()),'nominal contract')
    def call_nominal():return {p:model({k:frames[p][k].to_numpy() for k in GEO},p)for p in 'np'}
    out={'status':'INCOMPLETE','scope':'all-train nominal and same fixed old conditional stencil, no new candidate selection, no new MC, no adoption','source_sha256':sha(Path(__file__)),
         'lock_sha256':sha(HERE/'INVERSE_ACCELERATION_LOCK.md'),'hybrid_adapter_sha256':sha(H/'hybrid_circuit_model.py'),'exact_b_sha256':sha(P/'smooth_leakage_circuit_model.py'),
         'intrinsic_sha256':sha(P/'fast_intrinsic_inverse.py'),'risk_source_sha256':sha(src),'fit_seconds':fit_seconds,'checks':{}}
    try:
        rec={'nested':[],'intrinsic':[]};diff=[]
        for i in range(3):
            arms={}
            for tag in (('nested','intrinsic') if i%2==0 else ('intrinsic','nested')):
                val,calls,stats=run_arm(funcs[tag],call_nominal);arms[tag]=(val,calls);rec[tag].append(stats)
            a,b=arms['nested'],arms['intrinsic'];equal=equivalent(a[1],b[1]);equal['max_lgIV_abs_decade']=0.;equal['max_IdVd_relative']=0.;equal['max_Cgg_relative']=0.
            need(all(len(x)==2 for x in (a[1],b[1])) and sum(len(x['vt']) for x in a[1])==2400,'nominal inverse count')
            for p in 'np':
                ca,cb=a[0][p],b[0][p]
                need(set(ca)==set(cb) and all(np.array_equal(ca[k],cb[k]) for k in ca if k!='Vt0'),'nominal other CP mismatch')
                u,v=official(ca),official(cb)
                need(np.isfinite(u).all() and np.isfinite(v).all() and (u[:,IVD]>0).all() and (u[:,44:]>0).all(),'invalid curves')
                need((u[:,[28,36]]==0).all() and (v[:,[28,36]]==0).all(),'zero Vd mismatch')
                equal['max_lgIV_abs_decade']=max(equal['max_lgIV_abs_decade'],float(np.max(np.abs(u[:,:28]-v[:,:28]))))
                equal['max_IdVd_relative']=max(equal['max_IdVd_relative'],float(np.max(np.abs(u[:,IVD]-v[:,IVD])/u[:,IVD])))
                equal['max_Cgg_relative']=max(equal['max_Cgg_relative'],float(np.max(np.abs(u[:,44:]-v[:,44:])/u[:,44:])))
            equal['all_nominal_other_CP_bitwise_equal']=True;diff.append(equal)
        ne={k:{j:float(np.median([x[j] for x in v]))for j in ('wall_seconds','inverse_seconds')}for k,v in rec.items()}
        out['checks']['nominal']={'runs':rec,'median_times':ne,'wall_speedup':ne['nested']['wall_seconds']/ne['intrinsic']['wall_seconds'],
                                   'inverse_speedup':ne['nested']['inverse_seconds']/ne['intrinsic']['inverse_seconds'],
                                   'comparisons':diff,'workspace':memory(1200)}
        print('NOMINAL',json.dumps(out['checks']['nominal'],allow_nan=False),flush=True)
        # Prior fixed stencil exactly (the earlier benchmark used these indices and Vth values).
        keys=ns['keys'];qmc=ns['qmc'];c=ns['c']
        designs=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),ns['bounds'][:,0],ns['bounds'][:,1]);designs=designs[c.process_ok({k:designs[:,keys.index(k)]for k in keys if k not in ('Wn','Wp')})][:24]
        need(len(designs)==24,'fixed shape count'); vth=np.full(24,.375)
        for budget in ('q256','q1024'):
            Z=ns[budget];arms={};stats={}
            for tag in ('nested','intrinsic'):
                val,calls,d=run_arm(funcs[tag],lambda:ns['risk'](designs,vth,Z));arms[tag]=(val,calls)
                need(len(calls)==2 and d['inverse_rows']==2*24*len(Z),'stencil inverse batch count')
                need(np.isfinite(val).all() and (val>=0).all() and (val<=1).all(),'invalid conditional risk')
                d.update(risk_min=float(val.min()),risk_max=float(val.max()),nearest_threshold_abs=float(np.min(np.abs(val-ns['delta']))),threshold_passes=int(np.sum(val<=ns['delta'])))
                stats[tag]=d
            a,b=arms['nested'],arms['intrinsic'];equal=equivalent(a[1],b[1]);r0,r1=a[0],b[0]
            equal.update(risk_max_abs=float(np.max(np.abs(r0-r1))),risk_mean_abs=float(np.mean(np.abs(r0-r1))),threshold_status_mismatch=int(np.sum((r0<=ns['delta'])!=(r1<=ns['delta']))),
                         wall_speedup=stats['nested']['wall_seconds']/stats['intrinsic']['wall_seconds'],inverse_speedup=stats['nested']['inverse_seconds']/stats['intrinsic']['inverse_seconds'])
            out['checks'][budget]={**stats,'comparison':equal,'workspace':memory(24*len(Z))}
            print(budget,json.dumps(out['checks'][budget],allow_nan=False),flush=True)
        out['status']='COMPLETE_NUMERICAL_COMPARISON_NOT_NEAR_THRESHOLD_CERTIFICATE'
    except Exception as e:
        out['status']='HOLD';out['failure']=str(e);print('HOLD',repr(e),flush=True)
    finally:hy.b.invert_cp=original
    (HERE/'hybrid_inverse_bench_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
