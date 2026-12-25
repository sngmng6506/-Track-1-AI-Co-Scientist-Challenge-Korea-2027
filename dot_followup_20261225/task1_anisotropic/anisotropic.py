"""Single fixed trend-gradient-scaled scalar latent RBF, ten prior views."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
import latent_kernel as l
from latent_kernel import r,c,bounds,encode,decode_smooth,invert_vt,ids,VDD,need,summarize,gates,pooled
ALPHA=.1; LAMBDA=.001; STEP=.01
NAMES=('B','B_RBF','B_RBF_aniso')
def residual(x,xh,e):
    d=pdist(x,'euclidean');d=d[d>0]
    need(len(d)>0 and np.isfinite(d).all(),'pair distances')
    ell=float(np.median(d))
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=LAMBDA
    sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True)
    return H@sol, {'ell':ell,'max_normal_eq_error':float(np.max(np.abs(K@sol-e)))}
def fit(tr,te,cols):
    s=StandardScaler().fit(r.feature_raw(tr));x=s.transform(r.feature_raw(tr));xh=s.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    z,_=c.recover(tr,cols);sh=r.shares(tr);rz=z-c.offset(tr,True);sc=StandardScaler().fit(rz);md=Ridge(alpha=ALPHA).fit(X,sc.transform(rz));base=sc.inverse_transform(md.predict(Xh))+c.offset(te,True)
    lo,hi=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);y=tr[cols[14]].to_numpy();t=encode(y,lo,hi)
    need(np.max(np.abs(decode_smooth(t,lo,hi)-y))<1e-9,'train roundtrip')
    ys=StandardScaler().fit(t[:,None]);target=ys.transform(t[:,None]);head=Ridge(alpha=ALPHA).fit(X,target)
    trend=head.predict(Xh).reshape(-1,1);e=target-head.predict(X).reshape(-1,1)
    need(e.shape==(len(tr),1) and trend.shape==(len(te),1),'scalar target shape')
    # Fixed central derivative on training covariates only, original trend.
    g=[]
    for j in range(x.shape[1]):
        q=np.zeros(x.shape[1]);q[j]=STEP
        f=lambda xx:head.predict(sp.transform(p.transform(xx)))
        dd=(f(x+q)-f(x-q))/(2*STEP)
        g.append(float(np.sqrt(np.mean(dd**2))))
    g=np.array(g); med=float(np.median(g));need(np.isfinite(g).all() and med>0,'undefined training gradient scale')
    a=np.clip(np.sqrt(g/med),.5,2.)
    ri,di=residual(x,xh,e);ra,da=residual(x*a,xh*a,e)
    diag={'scale_min':float(a.min()),'scale_max':float(a.max()),
          'scale_at_low_bound_count':int(np.sum(a==.5)),'scale_at_high_bound_count':int(np.sum(a==2.)),
          'isotropic':di,'anisotropic':da}
    # No model weights or individual feature scales recorded.
    lh=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD);arms={};errs={}
    for arm,u in zip(NAMES,(trend,trend+ri,trend+ra)):
        try:
            lat=ys.inverse_transform(u.reshape(-1,1)).ravel();yp=decode_smooth(lat,*lh)
            need(np.all(lh[0]<yp) and np.all(yp<lh[1]),'non-strict bracket')
            cp,di=invert_vt(base,te.W.to_numpy(),sh,yp)
            need(cp is not None and di['other6_bitwise_equal'],'invalid inversion')
            need(np.array_equal(cp[:,1:],base[:,1:]),'other six CP changed')
            de=r.decode(cp,te.W.to_numpy(),sh)
            need(all(np.isfinite(de[k]).all() and (de[k]>0).all() for k in r.CP_KEYS),'invalid CP')
            need((de['n']>=1).all() and (de['Vt0']>1e-9).all() and (de['Vt0']<2.).all(),'physical CP bounds')
            f=r.forward(cp,te.W.to_numpy(),sh);arms[arm]=(cp,f)
        except ValueError as ex:errs[arm]=str(ex)
    return arms,diag,errs
def group_gate(a,b):
    return {(md+'_'+mt):bool(a[md][mt]+1e-12>=b[md][mt] if mt=='safe_optimal' else a[md][mt] is not None and b[md][mt] is not None and a[md][mt]<=b[md][mt]+1e-12) for md in ('grid','continuum') for mt in ('safe_optimal','conditional_regret')}
def main():
    cells={};qq={}
    old=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text())['cells']
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','dataset schema')
        masks={v:r.split(d,v) for v in l.VIEWS[:3]}
        masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for v,h in masks.items():
            key=f'{p}_{v}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leak')
            arms,diag,err=fit(tr,te,cols)
            rec=dict(train=len(tr),held=len(te),diagnostic=diag,errors=err,models={})
            truth=te[cols].to_numpy(float)
            for arm,(cp,z) in arms.items():
                try:
                    rec['models'][arm],qq[(key,arm)]=summarize(tr,te,cols,z)
                    rec['models'][arm]['halfVg_relative_MAE']=float(np.mean(np.abs(z[:,29:36]/truth[:,29:36]-1)))
                except ValueError as ex:rec['errors'][arm]=str(ex)
            for arm in ('B','B_RBF'):
                need(arm in rec['models'],'missing archive comparator')
                dif=max(abs(rec['models'][arm][k]-old[key]['models'][arm][k]) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism'))
                need(dif<=1e-10,'archive fingerprint mismatch')
                rec[arm+'_fingerprint_max_abs']=dif
            def cmp(a,b):
                if a not in rec['models']:return {'complete':False}
                g=gates(rec['models'][a],rec['models'][b]);g['other_six_exact']=bool(np.array_equal(arms[a][0][:,1:],arms[b][0][:,1:]))
                return g
            rec['gates']={'iso_vs_B':cmp('B_RBF','B'),'aniso_vs_B':cmp('B_RBF_aniso','B'),'aniso_vs_iso':cmp('B_RBF_aniso','B_RBF')}
            cells[key]=rec
            print(key,json.dumps({k:{m:v[m] for m in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism','halfVg_relative_MAE')} for k,v in rec['models'].items()}),json.dumps(rec['gates']),flush=True)
    equal={}
    if all(len(m['models'])==3 for m in cells.values()):
        ks=list(cells);grp={'all10':ks,'original6':[k for k in ks if k.split('_')[1] in l.VIEWS[:3]],'Vth4':[k for k in ks if k.split('_')[1] in l.VIEWS[3:]]}
        for name,keys in grp.items():
            equal[name]={arm:pooled(cells,keys,qq,arm)for arm in NAMES}
            for arm in NAMES:equal[name][arm]['equal_view_curve']['halfVg_relative_MAE']=float(np.mean([cells[k]['models'][arm]['halfVg_relative_MAE']for k in keys]))
            equal[name]['decision_equal_gates']={'iso_vs_B':group_gate(equal[name]['B_RBF'],equal[name]['B']),
                                              'aniso_vs_B':group_gate(equal[name]['B_RBF_aniso'],equal[name]['B']),
                                              'aniso_vs_iso':group_gate(equal[name]['B_RBF_aniso'],equal[name]['B_RBF'])}
    counts={}
    for name in ('iso_vs_B','aniso_vs_B','aniso_vs_iso'):
        gg=[m['gates'][name] for m in cells.values()]
        counts[name]={'passed':sum(sum(g.values()) for g in gg),'total':sum(len(g) for g in gg),'cells_all_pass':sum(all(g.values()) for g in gg)}
    result={'scope':'single train-trend gradient metric hypothesis, reused TRAIN held views, no official score or adoption',
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
            'cells':cells,'aggregate':equal,'gate_counts':counts}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('SUMMARY',json.dumps({'gate_counts':counts,'equal_all':equal.get('all10')},allow_nan=False),flush=True)
if __name__=='__main__':main()
