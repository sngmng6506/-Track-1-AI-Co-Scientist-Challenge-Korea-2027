"""Independent full-data offset adapter engineering check; no hidden labels.
Only aggregate metrics are saved, never predictions/weights/IDs/geometry."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,hashlib,json,time,resource
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
import offset_circuit_model as a
import latent_kernel as l
from mbcfet_kit.compact import idvg,idvd,cvg,VDD,process_ok
POS=np.r_[29:36,37:58]
def need(x,msg):
    if not bool(x):raise RuntimeError(msg)
def geo(d):return {k:d[k].to_numpy(float) for k in a.b.GEO}
def curves(cp):
    f=np.concatenate([np.log10(idvg(cp,.05)),np.log10(idvg(cp,VDD)),idvd(cp,VDD/2),idvd(cp,VDD),cvg(cp)],axis=1)
    need(np.isfinite(f).all() and (f[:,[28,36]]==0).all() and (f[:,POS]>0).all(),'curve contract')
    met=l.compatibility(f)
    need(met['invalid']==0 and all(x==0 for x in met['negative_increment_rows'].values()) and met['same_bias_endpoint_gt_1e_8_rows']==0,'physical compatibility')
    return f,met
def cp_err(x,y):
    need(set(x)==set(y),'CP key mismatch')
    for k in x:need(np.shape(x[k])==np.shape(y[k]),'CP shape mismatch')
    err=max(float(np.max(abs(x[k]-y[k])/np.maximum(abs(y[k]),1e-300))) for k in x)
    need(err<1e-9,'CP parity mismatch')
    return {'max_relative':err,'bitwise_all':all(np.array_equal(x[k],y[k]) for k in x)}
def curve_err(x,y):
    need(x.shape==y.shape and x.shape[1]==58,'curve shape mismatch')
    e={'log_max_abs_decades':float(np.max(abs(x[:,:28]-y[:,:28]))),
       'positive_max_relative':float(np.max(abs(x[:,POS]-y[:,POS])/y[:,POS])),
       'bitwise':bool(np.array_equal(x,y))}
    need(e['log_max_abs_decades']<1e-10 and e['positive_max_relative']<1e-9,'curve reference mismatch')
    return e
def independent(tr,inputs,cols):
    # Reimplement the prelocked root vt_offset.py fit with new scalers/head.
    old,diag,err=l.fit(tr,inputs,cols)
    need(set(old)=={'B','B_RBF'} and not err and diag['other_six_bitwise_equal_B'],'independent frozen carrier mismatch')
    s=StandardScaler().fit(l.r.feature_raw(tr))
    x=s.transform(l.r.feature_raw(tr));xh=s.transform(l.r.feature_raw(inputs))
    poly=PolynomialFeatures(3,include_bias=False).fit(x)
    sp=StandardScaler().fit(poly.transform(x));X=sp.transform(poly.transform(x));Xh=sp.transform(poly.transform(xh))
    z,_=l.c.recover(tr,cols)
    v=np.exp(z[:,0])-tr.Vth0.to_numpy();sv=StandardScaler().fit(v[:,None]);t=sv.transform(v[:,None])
    head=Ridge(alpha=.1).fit(X,t);trend=head.predict(Xh).reshape(-1,1);e=t-head.predict(X).reshape(-1,1)
    dist=pdist(x);ell=np.median(dist[dist>0])
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001
    sol=cho_solve(cho_factor(K),e);cor=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))@sol
    vt=inputs.Vth0.to_numpy()+sv.inverse_transform(trend+cor).ravel()
    need(np.isfinite(vt).all() and (vt>1e-9).all() and (vt<2.).all(),'strict independent Vt0')
    zhat=old['B_RBF'][0].copy();zhat[:,0]=np.log(vt)
    need(np.array_equal(zhat[:,1:],old['B_RBF'][0][:,1:]),'independent six CPs')
    sh=l.r.shares(tr)
    return l.r.decode(zhat,inputs.W.to_numpy(),sh),l.r.forward(zhat,inputs.W.to_numpy(),sh)
def reject(fn):
    try:fn()
    except ValueError:return True
    return False
def main():
    t0=time.perf_counter()
    m=a.fit_model()
    out={'scope':'engineering full-data resubstitution and 600 input-only nominal geometries, no hidden labels or score, no adoption',
         'source_sha256':hashlib.sha256((HERE/'offset_circuit_model.py').read_bytes()).hexdigest(),
         'check_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'lock_sha256':hashlib.sha256((HERE/'ADAPTER_LOCK.md').read_bytes()).hexdigest(),
         'parent_reference_sha256':hashlib.sha256((HERE/'vt_offset.py').read_bytes()).hexdigest(),
         'fit_seconds':time.perf_counter()-t0,'cross_kernel_block_bytes':a.CROSS_CHUNK*1200*8,'fit_diagnostics':m.offset_diag,'polarity':{}}
    for p in 'np':
        d=pd.read_csv(a.b.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        te=pd.read_csv(a.b.KIT/'data'/f'device_test_{p}_inputs.csv',usecols=a.b.GEO)
        need(len(d)==1200 and d.design_id.is_unique and len(te)==300 and len(cols)==58,'data schema')
        gt=pd.concat([d[a.b.GEO],te[a.b.GEO]],ignore_index=True)
        refCP,refF=independent(d,gt,cols)
        cell={}
        for name,frame,sl in [('train',d,slice(0,1200)),('provided_inputs',te,slice(1200,1500))]:
            g=geo(frame);cp=m(g,p);base=a.b.SmoothLeakageCircuitModel.__call__(m,g,p)
            need(all(np.array_equal(cp[k],base[k]) for k in cp if k!='Vt0'),'frozen non-Vt CP mismatch')
            need(np.isfinite(cp['Vt0']).all() and (cp['Vt0']>1e-9).all() and (cp['Vt0']<2.).all(),'nominal threshold domain')
            f,comp=curves(cp)
            md={'rows':len(frame),'frozen_other_CP_bitwise':True,'reference_CP':cp_err(cp,{k:v[sl] for k,v in refCP.items()}),
                'reference_curves':curve_err(f,refF[sl]),'compatibility':comp,'strict_nominal_threshold_all':True,
                'process_legal':int(np.sum(process_ok(g)))}
            rev=m({k:v[::-1] for k,v in g.items()},p)
            md['reverse_batch']=cp_err(cp,{k:v[::-1] for k,v in rev.items()})
            sel=[0,len(frame)//2,len(frame)-1]
            one=[m({k:float(v[i]) for k,v in g.items()},p) for i in sel]
            md['scalar_rows']=cp_err({k:v[sel] for k,v in cp.items()},{k:np.array([float(x[k]) for x in one]) for k in cp})
            if name=='train':
                q=l.r.per_errors(d[cols].to_numpy(),f)
                md['resubstitution_only']={'IV':float(q[0].mean()),'CV':float(q[1].mean()),'composite':float(q[2].mean()),'p95_Ioff':float(np.quantile(q[3],.95))}
            cell[name]=md
            if name=='provided_inputs':provided_cp=cp
        g=geo(te);ii=np.arange(2051)%17;xx=m.m[p][0].transform(a.b.feature_raw(te.iloc[ii]))
        _,_,x,ell,sol=m.offset_m[p]
        want=np.exp(-cdist(xx,x,'sqeuclidean')/(2*ell**2))@sol
        got=m.offset_correction(xx,p);err=float(np.max(abs(want-got)));need(err<1e-12,'cross-kernel chunk mismatch')
        cell['chunk_boundary']={'rows':len(ii),'direct_max_abs':err,'bitwise':bool(np.array_equal(want,got))}
        shape=(2,1025);ii=np.arange(2050)%17
        gg={k:v[ii].reshape(shape) for k,v in g.items()};cp=m(gg,p)
        need(cp['Vt0'].shape==shape,'broadcast shape')
        cell['broadcast_batch']={'shape':list(shape),'CP_parity':cp_err(cp,{k:v[ii].reshape(shape) for k,v in provided_cp.items()})}
        # Explicit geometry change with both scalar and array broadcasts.
        sm={k:v[:9,None] for k,v in g.items()}
        changes={'dLg':np.array([.01,-.01]),'dTsh':-.01,'dW':.01,'dTis':.01}
        explicit={k:v+np.asarray(changes.get(a.b.GEO_SHIFTS.get(k),0.)) for k,v in sm.items()}
        raw=m(sm,p,changes);manual=m(explicit,p)
        need(all(np.array_equal(raw[k],manual[k]) for k in raw),'geometry perturbation order')
        base=a.b.SmoothLeakageCircuitModel.__call__(m,sm,p,changes)
        need(all(np.array_equal(raw[k],base[k]) for k in raw if k!='Vt0'),'perturbed non-Vt parity')
        pv=2*a.b.NSH*(explicit['W']+explicit['Tsh']);ar=np.sqrt(pv*explicit['Lg']*1e-6)
        dv=np.full(raw['Vt0'].shape,.01);zv=np.full(raw['Vt0'].shape,.2)
        sh=m(sm,p,{**changes,'dVt':dv,'zvt':zv})
        want=raw['Vt0']+dv+zv*m.avt[p]/ar
        need(np.array_equal(want,sh['Vt0']) and all(np.array_equal(raw[k],sh[k]) for k in raw if k!='Vt0'),'additive shift order')
        # Exact same precomputed maps; only switch AVT coefficient as constructor does.
        old=m.avt
        try:
            m.avt=a.b.R19_REPORTED.copy()
            sh2=m(sm,p,{**changes,'dVt':dv,'zvt':zv})
            want2=raw['Vt0']+dv+zv*m.avt[p]/ar
            need(np.array_equal(want2,sh2['Vt0']) and all(np.array_equal(raw[k],sh2[k]) for k in raw if k!='Vt0'),'R19 shift order')
        finally:m.avt=old
        cell['variation_contract']={'shape':list(raw['Vt0'].shape),'explicit_geometry_bitwise':True,'other_CP_bitwise_B':True,
                                   'post_nominal_kit_AVT_exact':True,'post_nominal_R19_AVT_arithmetic_exact':True}
        one={k:v[:1] for k,v in g.items()}
        tests={'invalid_typ':reject(lambda:m(one,'bad')),
               'unknown_var':reject(lambda:m(one,p,{'bogus':0.})),
               'nonfinite_offset':reject(lambda:m(one,p,{'zvt':float('nan')})),
               'nonpositive_log_input':reject(lambda:m(dict(one,Lg=0.),p)),
               'nonfinite_geometry':reject(lambda:m(dict(one,Lg=float('nan')),p)),
               'empty':reject(lambda:m({k:v[:0] for k,v in one.items()},p))}
        saved=m.offset_correction
        try:
            m.offset_correction=lambda xh,typ:np.full((len(xh),1),-1e9)
            tests['forced_below_strict_domain']=reject(lambda:m(one,p))
            m.offset_correction=lambda xh,typ:np.full((len(xh),1),1e9)
            tests['forced_above_strict_domain']=reject(lambda:m(one,p))
        finally:m.offset_correction=saved
        need(all(tests.values()),'negative guard')
        cell['negative_tests']=tests;out['polarity'][p]=cell
        print(p,json.dumps(cell,allow_nan=False),flush=True)
    out['peak_process_maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['elapsed_seconds']=time.perf_counter()-t0
    (HERE/'offset_adapter_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('PASS',flush=True)
if __name__=='__main__':main()
