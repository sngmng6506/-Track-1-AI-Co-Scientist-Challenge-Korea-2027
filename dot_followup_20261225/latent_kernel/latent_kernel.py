"""One fixed B latent residual-KRR proposal. TRAIN held-view exploratory replay."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('pilot','recovered','bounded','frontier')]
import root_pilot as r,cubic_pilot as c
from ioff_inverse_pilot import invert_vt
from smooth_interval import bounds,encode,decode_smooth
from frontier_audit import outcome,aggregate
from mbcfet_kit.compact import ids,VDD,process_ok
ALPHA=.1; LAMBDA=.001
VIEWS=('lowW','joint','random','lowVth','highVth')
MODELS=('B','B_RBF')
def need(cond,msg='validation failed'):
    if not bool(cond):raise ValueError(msg)
def fit(tr,te,cols):
    # Exactly same frozen B train pipeline, plus a fixed residual-KRR scalar head.
    s=StandardScaler().fit(r.feature_raw(tr));x=s.transform(r.feature_raw(tr));xh=s.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    z,_=c.recover(tr,cols);sh=r.shares(tr);rz=z-c.offset(tr,True);sc=StandardScaler().fit(rz);md=Ridge(alpha=ALPHA).fit(X,sc.transform(rz));base=sc.inverse_transform(md.predict(Xh))+c.offset(te,True)
    l,h=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);y=tr[cols[14]].to_numpy();t=encode(y,l,h)
    need(np.max(np.abs(decode_smooth(t,l,h)-y))<1e-9,'train roundtrip')
    ys=StandardScaler().fit(t[:,None]);target=ys.transform(t[:,None]);head=Ridge(alpha=ALPHA).fit(X,target)
    trend=head.predict(Xh).reshape(-1,1);e=target-head.predict(X).reshape(-1,1);need(e.shape==(len(tr),1) and trend.shape==(len(te),1),'scalar target shape')
    d=pdist(x,'euclidean');d=d[d>0];need(len(d)>0 and np.isfinite(d).all(),'pair distances')
    ell=float(np.median(d));K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=LAMBDA
    sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True);res=H@sol
    diag={'ell':ell,'lambda':LAMBDA,'alpha':ALPHA,'train_residual_rms_standardized':float(np.sqrt(np.mean(e**2))),
          'held_correction_rms_standardized':float(np.sqrt(np.mean(res**2))),
          'normal_equation_max_abs_residual':float(np.max(np.abs(K@sol-e)))}
    lh=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD);arms={};errors={}
    for arm,u in zip(MODELS,(trend,trend+res)):
        try:
            lat=ys.inverse_transform(u.reshape(-1,1)).ravel();yp=decode_smooth(lat,*lh)
            need(np.all(lh[0]<yp) and np.all(yp<lh[1]),'non-strict bracket')
            cp,di=invert_vt(base,te.W.to_numpy(),sh,yp)
            diag[arm]=di;need(cp is not None and di['other6_bitwise_equal'],'invalid inversion')
            need(np.array_equal(cp[:,1:],base[:,1:]),'other six CP changed')
            de=r.decode(cp,te.W.to_numpy(),sh)
            need(all(np.isfinite(de[k]).all() and (de[k]>0).all() for k in r.CP_KEYS),'invalid CP')
            need((de['n']>=1).all(),'invalid n')
            need((de['Vt0']>1e-9).all() and (de['Vt0']<2.).all(),'invalid Vt0')
            curves=r.forward(cp,te.W.to_numpy(),sh);arms[arm]=(cp,curves)
        except ValueError as exc:errors[arm]=str(exc)
    if len(arms)==2:
        need(np.array_equal(arms['B'][0][:,1:],arms['B_RBF'][0][:,1:]),'B other6 mismatch')
        diag['other_six_bitwise_equal_B']=True
    return arms,diag,errors
def compatibility(f):
    finite=np.isfinite(f).all(axis=1);positive=np.r_[29:36,37:58]
    valid=finite&(f[:,[28,36]]==0).all(axis=1)&(f[:,positive]>0).all(axis=1)
    need(np.all(valid),'invalid curve output')
    tol=1e-10;lg=np.log10(f[:,positive]);d0=lg[:,:7];d1=lg[:,7:14];cv=lg[:,14:]
    vv={}
    def count(k,v):vv[k]=int(np.any(v < -tol,axis=1).sum())
    count('IdVg_lowVd_decrease',np.diff(f[:,:14],axis=1));count('IdVg_highVd_decrease',np.diff(f[:,14:28],axis=1))
    count('IdVd_halfVg_decrease',np.diff(d0,axis=1));count('IdVd_fullVg_decrease',np.diff(d1,axis=1))
    count('CggVg_decrease',np.diff(cv,axis=1));count('IdVg_crossVd_inverted',f[:,14:28]-f[:,:14]);count('IdVd_crossVg_inverted',d1-d0)
    err=np.abs(np.log10(f[:,43])-f[:,27])
    return dict(invalid=int((~valid).sum()),negative_increment_rows=vv,same_bias_endpoint_gt_1e_8_rows=int((err>1e-8).sum()),same_bias_endpoint_max_abs_decades=float(err.max()))
def summarize(tr,te,cols,f):
    truth=te[cols].to_numpy(float);q=r.per_errors(truth,f)
    m=dict(IV=float(q[0].mean()),CV=float(q[1].mean()),composite=float(q[2].mean()),p95_Ioff=float(np.quantile(q[3],.95)),p95_Ioff_optimism=float(np.quantile(np.maximum(0.,truth[:,14]-f[:,14]),.95)),rows=len(te),compatibility=compatibility(f))
    legal=process_ok({k:te[k].to_numpy() for k in r.GEO});pc=int(legal.sum());ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();pi=10**f[:,27];pl=10**f[:,14]
    need(pc>0 and np.all(pi>0)&np.all(pl>0) and np.isfinite(pi).all() and np.isfinite(pl).all(),'invalid design inputs')
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]])
    br=np.unique(np.r_[lo,hi,np.log10(tl[legal]),np.log10(pl[legal])]);br=br[(br>=lo)&(br<=hi)]
    ev=lambda t:outcome(t,ti,tl,pi,pl,legal)
    m['frontier']={'grid':aggregate([ev(t) for t in caps],np.ones(9),pc),'continuum':aggregate([ev(t) for t in 10**((br[1:]+br[:-1])/2)],np.diff(br),pc)}
    return m,q
def gates(c,b):
    g=dict(IV=c['IV']<=1.05*b['IV'],CV=c['CV']<=1.05*b['CV'],p95_Ioff=c['p95_Ioff']<=.95*b['p95_Ioff'],
        p95_Ioff_optimism=c['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12,
        zero_invalid=c['compatibility']['invalid']==0,
        physical_compatibility=all(v<=b['compatibility']['negative_increment_rows'][k] for k,v in c['compatibility']['negative_increment_rows'].items()) and c['compatibility']['same_bias_endpoint_gt_1e_8_rows']==0)
    for mode in ('grid','continuum'):
        g[mode+'_false_nonincrease']=c['frontier'][mode]['false_selected']<=b['frontier'][mode]['false_selected']+1e-12
        g[mode+'_zero_miss']=c['frontier'][mode]['missed_feasible']<=1e-12
    return {k:bool(v) for k,v in g.items()}
def pooled(cells,keys,qq,arm):
    rr=[cells[k]['models'][arm] for k in keys]
    eq={k:float(np.mean([m[k] for m in rr])) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism')}
    z=[np.concatenate([qq[(k,arm)][j] for k in keys]) for j in range(4)]
    ans=dict(memberships=sum(m['rows'] for m in rr),equal_view_curve=eq,pooled_memberships_curve=dict(IV=float(z[0].mean()),CV=float(z[1].mean()),composite=float(z[2].mean()),p95_Ioff=float(np.quantile(z[3],.95))))
    for mode in ('grid','continuum'):
        xs=[m['frontier'][mode] for m in rr];agg={k:float(np.mean([m[k] for m in xs])) for k in xs[0] if k!='conditional_regret'}
        agg['conditional_regret']=agg['regret_mass']/agg['safe_mass'] if agg['safe_mass']>0 else None
        ans[mode]=agg
    ans['compatibility']={'invalid_memberships':sum(m['compatibility']['invalid'] for m in rr),'negative_increment_memberships':{k:sum(m['compatibility']['negative_increment_rows'][k] for m in rr) for k in rr[0]['compatibility']['negative_increment_rows']},'same_bias_endpoint_max_abs_decades':max(m['compatibility']['same_bias_endpoint_max_abs_decades'] for m in rr)}
    return ans
def main():
    cells={};qq={};vref=json.loads((HERE.parent/'vth_stress'/'vth_edge_aggregate.json').read_text())
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','dataset schema')
        previous=json.loads((HERE.parent/'bounded'/f'smooth_{p}'/'metrics.json').read_text())
        masks={v:r.split(d,v) for v in VIEWS[:3]};masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for v,h in masks.items():
            label=f'{p}_{v}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leak')
            arms,diag,err=fit(tr,te,cols);record=dict(train=len(tr),held=len(te),diagnostic=diag,errors=err,models={})
            for arm,(_,f) in arms.items():
                try:record['models'][arm],qq[(label,arm)]=summarize(tr,te,cols,f)
                except ValueError as ex:record['errors'][arm]=str(ex)
            if 'B' in record['models']:
                ref=previous[v]['candidate'] if v in previous else vref['cells'][label]['metrics']['B']
                m=record['models']['B'];diff=max(abs(m[k]-ref[k]) for k in ('IV','CV','composite','p95_Ioff'))
                need(diff<=1e-10,'B archived fingerprint failed '+label)
                record['B_fingerprint_max_abs']=diff
            if len(record['models'])==2:
                record['gates']=gates(record['models']['B_RBF'],record['models']['B']);record['gates']['other_six_exact']=diag['other_six_bitwise_equal_B']
            else:record['gates']={'complete':False}
            cells[label]=record
            print(label,json.dumps(dict(errors=record['errors'],metrics={k:{j:v[j] for j in ('IV','CV','p95_Ioff','p95_Ioff_optimism')} for k,v in record['models'].items()},gates=record['gates']),allow_nan=False),flush=True)
    allkeys=list(cells);original=[k for k in allkeys if k.split('_')[1] in VIEWS[:3]]
    equal={}
    if all(len(r['models'])==2 for r in cells.values()):
        for group,keys in {'all10':allkeys,'original6':original,'Vth4':[k for k in allkeys if k not in original]}.items():
            equal[group]={arm:pooled(cells,keys,qq,arm) for arm in MODELS}
        for group in equal:
            b=equal[group]['B'];c=equal[group]['B_RBF'];gg={}
            for mode in ('grid','continuum'):
                gg[mode+'_safe_optimal_non_decrease']=c[mode]['safe_optimal']+1e-12>=b[mode]['safe_optimal']
                gg[mode+'_conditional_regret_nonincrease']=c[mode]['conditional_regret'] is not None and b[mode]['conditional_regret'] is not None and c[mode]['conditional_regret']<=b[mode]['conditional_regret']+1e-12
            equal[group]['decision_equal_gates']={k:bool(v) for k,v in gg.items()}
    out={'scope':'exploratory hypothesis motivated by earlier direct RBF result; reused TRAIN held views, no hidden/test, no tuning or model adoption',
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
         'cells':cells,'aggregate':equal,'all_cell_gates':all(all(m['gates'].values()) for m in cells.values()),
         'all_equal_gates':bool(equal and all(all(v['decision_equal_gates'].values()) for v in equal.values()))}
    (HERE/'latent_kernel_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(equal,allow_nan=False),flush=True)
if __name__=='__main__':main()
