"""Fixed direct threshold residual comparison; no hidden labels or candidate adoption."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import pdist,cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import fit, summarize, gates, pooled, compatibility, r, c, ALPHA,LAMBDA,need,VIEWS
MODELS=('B','B_RBF','Vt_cubic','Vt_RBF')
def fit_direct(tr,te,cols,baseline):
    s=StandardScaler().fit(r.feature_raw(tr));x=s.transform(r.feature_raw(tr));xh=s.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    z,_=c.recover(tr,cols)
    ys=StandardScaler().fit(z[:,0,None]);target=ys.transform(z[:,0,None])
    head=Ridge(alpha=ALPHA).fit(X,target)
    yh=head.predict(Xh).reshape(-1,1);res=target-head.predict(X).reshape(-1,1)
    ds=pdist(x);ell=float(np.median(ds[ds>0]));need(np.isfinite(ell) and ell>0)
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell*ell));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell*ell));K.flat[::len(K)+1]+=LAMBDA
    sol=cho_solve(cho_factor(K,lower=True,check_finite=True),res,check_finite=True)
    sh=r.shares(tr);arms={};err={}
    for arm,t in [('Vt_cubic',yh),('Vt_RBF',yh+H@sol)]:
        try:
            cp=baseline.copy();cp[:,0]=ys.inverse_transform(t).ravel()
            need(np.array_equal(cp[:,1:],baseline[:,1:]),'non-threshold CP change')
            physical=r.decode(cp,te.W.to_numpy(),sh)
            need(all(np.isfinite(v).all() and (v>0).all() for k,v in physical.items() if k in r.CP_KEYS),'invalid CP')
            need((physical['Vt0']>1e-9).all() and (physical['Vt0']<2).all() and (physical['n']>=1).all(),'invalid strict interior')
            f=r.forward(cp,te.W.to_numpy(),sh)
            vc=compatibility(f);need(vc['invalid']==0,'invalid curves')
            need(not any(vc['negative_increment_rows'].values()) and vc['same_bias_endpoint_gt_1e_8_rows']==0,'physical violation')
            arms[arm]=(cp,f)
        except ValueError as e:err[arm]=str(e)
    return arms,err
def main():
    prior=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text())
    cells={};qq={};fingerprint=0.
    for pol in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];need(len(d)==1200 and d.design_id.is_unique and len(cols)==58)
        masks={v:r.split(d,v) for v in VIEWS[:3]};masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for view,h in masks.items():
            label=pol+'_'+view;tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leak')
            arms,diag,err=fit(tr,te,cols);need(set(arms)=={'B','B_RBF'} and not err and diag['other_six_bitwise_equal_B'])
            new,errors=fit_direct(tr,te,cols,arms['B'][0]);arms.update(new)
            rec={'train':len(tr),'held':len(te),'models':{},'errors':errors,'gates':{}}
            truth=te[cols].to_numpy(float);vt_true=np.log(te.Vtlin.to_numpy()+.05*(te.Vtlin.to_numpy()-te.Vtsat.to_numpy())/.6)
            for arm,(cp,f) in arms.items():
                m,q=summarize(tr,te,cols,f);qq[(label,arm)]=q
                m['half_Vg_IdVd_MARE']=float(np.mean(np.abs(f[:,29:36]/truth[:,29:36]-1)))
                m['log_Vt0_MAE']=float(np.mean(np.abs(cp[:,0]-vt_true)))
                rec['models'][arm]=m
                if arm in ('B','B_RBF'):
                    old=prior['cells'][label]['models'][arm]
                    diff=max(abs(m[k]-old[k]) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism'))
                    need(diff<=1e-10,'archived fingerprint '+label+' '+arm);fingerprint=max(fingerprint,diff)
            for arm in ('Vt_cubic','Vt_RBF'):
                rec['gates'][arm]={}
                for base in ('B','B_RBF'):
                    if arm not in rec['models']:rec['gates'][arm][base]={'complete':False};continue
                    g=gates(rec['models'][arm],rec['models'][base])
                    g['half_Vg_superiority_vs_RBF']=bool(rec['models'][arm]['half_Vg_IdVd_MARE']<=.95*rec['models']['B_RBF']['half_Vg_IdVd_MARE'])
                    g['other_six_exact']=bool(np.array_equal(arms[arm][0][:,1:],arms[base][0][:,1:]))
                    rec['gates'][arm][base]=g
            cells[label]=rec;print(label,json.dumps({'metrics':{a:{k:v[k] for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism','half_Vg_IdVd_MARE','log_Vt0_MAE')}for a,v in rec['models'].items()},'gates':rec['gates'],'errors':errors}),flush=True)
    ks=list(cells);ag={};eg={};gate_counts={}
    for arm in MODELS:
        if all(arm in v['models'] for v in cells.values()):
            ag[arm]=pooled(cells,ks,qq,arm)
            ag[arm]['equal_view_curve']['half_Vg_IdVd_MARE']=float(np.mean([v['models'][arm]['half_Vg_IdVd_MARE'] for v in cells.values()]))
            ag[arm]['equal_view_curve']['log_Vt0_MAE']=float(np.mean([v['models'][arm]['log_Vt0_MAE'] for v in cells.values()]))
        if arm.startswith('Vt'):
            gate_counts[arm]={base:{'passed':sum(sum(v['gates'][arm][base].values()) for v in cells.values()),'total':sum(len(v['gates'][arm][base]) for v in cells.values()),'full_cells':sum(all(v['gates'][arm][base].values()) for v in cells.values())}for base in ('B','B_RBF')}
            if arm in ag:
                a,b=ag[arm],ag['B_RBF'];eg[arm]={}
                for mode in ('grid','continuum'):
                    eg[arm][mode+'_safe_optimal_non_decrease']=bool(a[mode]['safe_optimal']+1e-12>=b[mode]['safe_optimal'])
                    eg[arm][mode+'_conditional_regret_nonincrease']=bool(a[mode]['conditional_regret'] is not None and b[mode]['conditional_regret'] is not None and a[mode]['conditional_regret']<=b[mode]['conditional_regret']+1e-12)
    out={'scope':'exploratory direct Vt0 threshold target, reused ten nominal train-held views; no actual score or adoption','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'max_archived_fingerprint':fingerprint,'cells':cells,'aggregate':ag,'gate_counts':gate_counts,'pooled_decision_gates_vs_B_RBF':eg}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('AGGREGATE',json.dumps({'aggregate':ag,'gate_counts':gate_counts,'pooled_decision_gates_vs_B_RBF':eg}),flush=True)
if __name__=='__main__':main()
