"""Existing fixed offset model OOF refit; conditional residual-sign sensitivity only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,math,json,hashlib
import numpy as np,pandas as pd
from scipy.optimize import brentq
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vt_offset_task3'))
import vt_offset_task3 as q
from mbcfet_kit.compact import logic_metrics,process_ok
TARGET='logId_vd0.65_vg0.00'
GRID=np.linspace(.2,.7,101)
LO,HI=q.SPEC['bounds']['Vth0']
STEPS=q.SPEC['knob_steps']
REF=dict(q.SPEC['reference_device'],W=20.)
Q=(.95,.9875)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(z):
    z=np.asarray(z,float);assert np.isfinite(z).all() and len(z)
    return {k:float(a) for k,a in zip(('min','mean','median','max'),(z.min(),z.mean(),np.median(z),z.max()))}
class Model:
    def __init__(self,tr,cols):
        x=q.feature_raw(tr)
        self.s=StandardScaler().fit(x);X=self.s.transform(x);self.pol=PolynomialFeatures(3,include_bias=False).fit(X)
        self.sp=StandardScaler().fit(self.pol.transform(X));f=self.sp.transform(self.pol.transform(X))
        z,_=q.recover(tr,cols);self.sh=q.shares(tr);r=z-q.offset(tr,True)
        self.sy=StandardScaler().fit(r);self.m=Ridge(alpha=.1).fit(f,self.sy.transform(r))
        v=np.exp(z[:,0])-tr.Vth0.to_numpy()
        self.sv=StandardScaler().fit(v[:,None]);t=self.sv.transform(v[:,None]);self.mv=Ridge(alpha=.1).fit(f,t)
        e=t-self.mv.predict(f).reshape(-1,1);D=pdist(X);self.ell=float(np.median(D[D>0]));self.X=X.copy()
        K=np.exp(-cdist(X,X,'sqeuclidean')/(2*self.ell**2));K.flat[::len(K)+1]+=.001
        self.sol=cho_solve(cho_factor(K),e)
    def cp(self,d):
        if not isinstance(d,pd.DataFrame):
            v=np.broadcast_arrays(*[np.asarray(d[k],float) for k in q.GEO])
            d=pd.DataFrame(dict(zip(q.GEO,[z.ravel() for z in v])))
        x=self.s.transform(q.feature_raw(d));f=self.sp.transform(self.pol.transform(x))
        z=self.sy.inverse_transform(self.m.predict(f))+q.offset(d,True)
        vt=d.Vth0.to_numpy()+self.sv.inverse_transform(self.mv.predict(f).reshape(-1,1)+np.exp(-cdist(x,self.X,'sqeuclidean')/(2*self.ell**2))@self.sol).ravel()
        assert np.isfinite(vt).all() and (vt>1e-9).all() and (vt<2).all()
        z[:,0]=np.log(vt)
        cp=q.decode(z,d.W.to_numpy(),self.sh)
        assert all(np.isfinite(v).all() and (v>0).all() for v in cp.values()) and (cp['n']>=1).all()
        return cp
def off_cp(cp):return q.ids(cp,0.,q.VDD)
def currents(models,d):
    a=np.column_stack([off_cp(models[p].cp(d)) for p in 'np'])
    assert np.isfinite(a).all() and (a>0).all()
    return a
def lm(models,d):
    cp=[models[p].cp(d) for p in 'np'];out=logic_metrics(*cp)
    assert np.allclose(out['leak'],currents(models,d).mean(1),rtol=1e-14,atol=0)
    return {k:float(v[0]) for k,v in out.items()}
def root_for(fn):
    y=np.asarray(fn(GRID))
    assert y.shape==(101,) and np.isfinite(y).all() and (y>0).all() and (np.diff(y)<0).all() and y[0]>1>y[-1]
    r=float(brentq(lambda v:float(np.log(fn(v)[0])),.2,.7,xtol=1e-14));assert abs(np.log(fn(r)[0]))<1e-8
    return r
def replay(models):
    ref=lm(models,REF);rr=currents(models,REF)[0];rows={}
    for step in STEPS:
        d=dict(REF);knob=step['knob'];d[knob]+=step['step'];assert process_ok(d)
        fn=lambda v:currents(models,dict(d,Vth0=v)).mean(1)/ref['leak']
        root=root_for(fn);d1=dict(d,Vth0=root);delay=100*(lm(models,d1)['tpd']/ref['tpd']-1)
        lower=float(fn(LO)[0]);upper=float(fn(HI)[0]);sl=(np.log10(fn(HI+1e-5)[0])-np.log10(fn(HI-1e-5)[0]))/2e-5
        rows[knob]={'root':root,'delay':delay,'range':bool(LO<=root<=HI),'edge_pct':100*(upper-1),'edge_log10_slope':float(sl)}
    ranks={k:i+1 for i,(k,v) in enumerate(sorted(rows.items(),key=lambda kv:kv[1]['delay']))}
    for k,v in rows.items():v['rank']=ranks[k]
    return rows,rr
def conditional(models,rr,radii):
    d=dict(REF);d['Tsh']+=next(s['step'] for s in STEPS if s['knob']=='Tsh')
    a=np.power(10.,radii);lo_ref=float(np.mean(rr/a));hi_ref=float(np.mean(rr*a))
    low=lambda v:np.mean(currents(models,dict(d,Vth0=v))/a[None,:],axis=1)/hi_ref
    high=lambda v:np.mean(currents(models,dict(d,Vth0=v))*a[None,:],axis=1)/lo_ref
    lo,hi=float(low(HI)[0]),float(high(HI)[0]);assert lo<=hi
    rl=root_for(low);rh=root_for(high);assert rl<=rh
    return {'ratio_lo':lo,'ratio_hi':hi,'root_lo':rl,'root_hi':rh,'resolved_above':bool(lo>1),'resolved_below':bool(hi<1),'unresolved':bool(lo<=1<=hi),'straddles_nominal_upper':bool(rl<=HI<=rh)}
def load():
    data={};folds={};cols={}
    for p in 'np':
        d=pd.read_csv(q.KIT/'data'/f'device_train_{p}.csv');c=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(d)==1200 and d.design_id.is_unique and not d[q.GEO].duplicated().any() and len(c)==58 and c[14]==TARGET
        order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}'.encode()).digest())
        h=np.empty(1200,int);h[order]=np.arange(1200)%5;assert np.array_equal(np.bincount(h),np.full(5,240))
        data[p]=d;folds[p]=h;cols[p]=c
    return data,folds,cols
def main():
    data,folds,cols=load();full={p:Model(data[p],cols[p]) for p in 'np'}
    reference,_=replay(full)
    old=json.loads((HERE.parent/'task2_vt_offset'/'aggregate.json').read_text())['models']['offset_RBF']['Tsh_upper_edge']
    fp=max(abs(reference['Tsh']['root']-HI-old['root_minus_upper_V']),abs(reference['Tsh']['edge_pct']-old['endpoint_leak_pct']))
    assert fp<1e-9,fp
    del full
    replays=[];errs=[];scenarios=[];radii_rows=[]
    for j in range(5):
        models={};er=[]
        for p in 'np':
            h=folds[p]==j;d=data[p];tr=d[~h];te=d[h]
            assert len(tr)==960 and len(te)==240 and set(tr.design_id).isdisjoint(te.design_id) and not set(map(tuple,tr[q.GEO].to_numpy())).intersection(map(tuple,te[q.GEO].to_numpy()))
            model=Model(tr,cols[p]);models[p]=model
            e=np.abs(np.log10(off_cp(model.cp(te[q.GEO])))-te[TARGET].to_numpy())
            assert np.isfinite(e).all();er.append(e);errs.append(e)
            # Exact prior archived per-fold absolute p95 fingerprint (ordinary interpolation).
            oldo=json.loads((HERE.parent/'task1_vt_offset_oof'/'aggregate.json').read_text())['cells'][p+'_'+str(j)]['metrics']['offset_RBF']['p95_Ioff']
            assert abs(np.quantile(e,.95)-oldo)<1e-10
        rows,rr=replay(models);replays.append(rows)
        radii={str(z):np.array([np.sort(e)[min(len(e),math.ceil((len(e)+1)*z))-1] for e in er]) for z in Q}
        radii_rows.append(radii)
        scenarios.append({k:conditional(models,rr,r) for k,r in radii.items()})
        print('fold',j,'all seven central roots valid',flush=True)
    O=np.concatenate(errs);P=float(np.quantile(O,.95));prior=json.loads((HERE.parent/'task1_vt_offset_oof'/'public_summary.json').read_text())['aggregate']['offset_RBF']['p95_Ioff']
    assert abs(P-prior)<1e-10
    knobs={}
    for s in STEPS:
        k=s['knob'];r=[row[k] for row in replays];knobs[k]={'root_shift_from_full_uV':stats([1e6*(x['root']-reference[k]['root']) for x in r]),
            'nominal_range_passes_of_5':sum(x['range'] for x in r),'delay_delta_from_full_pp':stats([x['delay']-reference[k]['delay'] for x in r]),
            'rank_matches_of_5':sum(x['rank']==reference[k]['rank'] for x in r),'delay_sign_matches_of_5':int(sum(np.sign(x['delay'])==np.sign(reference[k]['delay']) for x in r))}
    # Aggregate scenarios, no per-fold prediction rows or geometry.
    sens={}
    for z in Q:
        k=str(z);r=[s[k] for s in scenarios];rad=np.stack([s[k] for s in radii_rows])
        sens[k]={'calibration_abs_log10_Ioff_radius_by_polarity':{p:stats(rad[:,i]) for i,p in enumerate('np')},
                 'Tsh_endpoint_ratio_lo_pct':stats([100*(x['ratio_lo']-1) for x in r]),
                 'Tsh_endpoint_ratio_hi_pct':stats([100*(x['ratio_hi']-1) for x in r]),
                 'Tsh_root_lo_minus_upper_uV':stats([1e6*(x['root_lo']-HI) for x in r]),'Tsh_root_hi_minus_upper_uV':stats([1e6*(x['root_hi']-HI) for x in r]),
                 'resolved_above_of_5':sum(x['resolved_above'] for x in r),'resolved_below_of_5':sum(x['resolved_below'] for x in r),'unresolved_of_5':sum(x['unresolved'] for x in r),
                 'conditional_root_band_straddles_upper_of_5':sum(x['straddles_nominal_upper'] for x in r)}
    tsh=[s['Tsh'] for s in replays];p=reference['Tsh']['edge_pct']/100;delta=p/(2+p);half=math.log10(1+p)/2
    result={'scope':'Fixed five historical nominal folds, exact same-leak central roots; residual bounds only hypothetical uniform sensitivity scenarios, not confidence/safety or hidden scores.',
            'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'full_Tsh_fingerprint_abs_diff':fp,
            'OOF_p95_Ioff_abs_dec':P,'OOF_p95_fingerprint_abs_diff':abs(P-prior),
            'fold_models':5,'paired_root_count':35,'nominal_range_pass_count':int(sum(k['nominal_range_passes_of_5'] for k in knobs.values())),
            'knob_aggregate':knobs,'Tsh_root_minus_upper_uV':stats([1e6*(x['root']-HI) for x in tsh]),
            'Tsh_endpoint_leak_residual_pct':stats([x['edge_pct'] for x in tsh]),'Tsh_endpoint_local_log10_leak_slope_per_V':stats([x['edge_log10_slope'] for x in tsh]),
            'Tsh_central_positive_overflow_count':sum(x['root']>HI for x in tsh),
            'conditional_residual_sensitivity':sens,
            'full_model_resolution_requirement':{'Tsh_edge_relative_leak_residual_pct':100*p,'worst_case_each_point_relative_error_max_pct':100*delta,'uniform_each_point_log10_abs_error_max_dec':half,
              'observed_all_OOF_p95_to_required_half_log_error_ratio':P/half}}
    (HERE/'public_compact.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
