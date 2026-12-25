"""Fixed Vt0-workfunction residual transfer; paired held local distribution, no new MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from scipy.stats import norm,chi2
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/p) for p in ('pilot','recovered','bounded')]
from root_pilot import KIT,GEO,feature_raw,shares,decode
from cubic_pilot import recover,offset
from ioff_inverse_pilot import invert_vt
from smooth_interval import encode,decode_smooth,bounds
from mbcfet_kit.compact import NSH,VDD,SPEC,ids
Z=float(norm.ppf(.95))
NODES,WGTS=np.polynomial.legendre.leggauss(64)
KEYS=['Lg','Tsh','W','Tis']
NAMES=['B','B_RBF','offset_RBF']
OUT=['Vtsat','log10_Ion']
local=SPEC['variation']['local_within_die_sigma']
def values(cp):
    a=np.column_stack([cp['Vt0']-VDD*cp['dibl'],np.log10(ids(cp,VDD,VDD))])
    assert np.isfinite(a).all()
    return a
def fit(tr,cols):
    x=feature_raw(tr);sx=StandardScaler().fit(x);p=PolynomialFeatures(3,include_bias=False).fit(sx.transform(x));sp=StandardScaler().fit(p.transform(sx.transform(x)))
    f=lambda d:sp.transform(p.transform(sx.transform(feature_raw(d))))
    xx=f(tr);z,_=recover(tr,cols);sh=shares(tr);rz=z-offset(tr,True)
    s=StandardScaler().fit(rz);m=Ridge(alpha=.1).fit(xx,s.transform(rz))
    lo,hi=bounds(decode(z,tr.W.to_numpy(),sh),ids,VDD); y=tr[cols[14]].to_numpy();t=encode(y,lo,hi)
    assert np.max(np.abs(decode_smooth(t,lo,hi)-y))<1e-9
    sb=StandardScaler().fit(t[:,None]);target=sb.transform(t[:,None]);mb=Ridge(alpha=.1).fit(xx,target)
    train_std=sx.transform(x)
    dist=pdist(train_std,'euclidean');dist=dist[dist>0]
    assert len(dist)>0 and np.isfinite(dist).all()
    ell=float(np.median(dist));lamb=.001
    K=np.exp(-cdist(train_std,train_std,'sqeuclidean')/(2*ell*ell));K.flat[::len(K)+1]+=lamb
    e=target-mb.predict(xx).reshape(-1,1);assert e.shape==(len(tr),1)
    sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True)
    err=float(np.max(np.abs(K@sol-e)));assert np.isfinite(err)
    diag={'ell':ell,'lambda':lamb,'normal_equation_max_abs_residual':err,'train_residual_rms_standardized':float(np.sqrt(np.mean(e**2)))}
    # Independent root offset target fit, exact same x/xx matrix, stable 2-D head.
    ov=np.exp(z[:,0])-tr.Vth0.to_numpy()
    osv=StandardScaler().fit(ov[:,None]);ot=osv.transform(ov[:,None])
    om=Ridge(alpha=.1).fit(xx,ot)
    oe=ot-om.predict(xx).reshape(-1,1);assert oe.shape==(len(tr),1)
    # Root offset uses upper Cholesky (default), not B_RBF's lower.
    osol=cho_solve(cho_factor(K),oe)
    assert np.isfinite(osol).all()
    diag['offset_normal_equation_max_abs_residual']=float(np.max(np.abs(K@osol-oe)))
    def both(d):
        xh=f(d);u=s.inverse_transform(m.predict(xh))+offset(d,True);cp=decode(u,d.W.to_numpy(),sh)
        base=mb.predict(xh).reshape(-1,1)
        std=sx.transform(feature_raw(d));H=np.exp(-cdist(std,train_std,'sqeuclidean')/(2*ell*ell))
        out=[];lg=[]
        lh=bounds(cp,ids,VDD)
        for name,lat in zip(NAMES[:2],(base,base+H@sol)):
            yy=decode_smooth(sb.inverse_transform(lat).ravel(),*lh)
            assert np.all(lh[0]<yy) and np.all(yy<lh[1])
            ub,dd=invert_vt(u,d.W.to_numpy(),sh,yy)
            if ub is None or not dd['other6_bitwise_equal']: raise ValueError(name+" inverse invalid "+str(dd))
            assert np.array_equal(u[:,1:],ub[:,1:]) and np.all(np.isfinite(ub))
            de=decode(ub,d.W.to_numpy(),sh);assert np.all(de['Vt0']>1e-9) and np.all(de['Vt0']<2.)
            assert all(np.isfinite(v).all() and (v>0).all() for v in de.values())
            assert (de['n']>=1).all()
            out.append(de);lg.append(ub)
        assert np.array_equal(lg[0][:,1:],lg[1][:,1:])
        vt=d.Vth0.to_numpy()+osv.inverse_transform(om.predict(xh).reshape(-1,1)+H@osol).ravel()
        if not(np.isfinite(vt).all() and np.all(vt>1e-9) and np.all(vt<2.)):
            raise ValueError("offset_RBF strict threshold domain HOLD")
        ub=u.copy();ub[:,0]=np.log(vt);assert np.array_equal(ub[:,1:],u[:,1:])
        de=decode(ub,d.W.to_numpy(),sh)
        assert all(np.isfinite(v).all() and (v>0).all() for v in de.values()) and np.all(de['n']>=1) and np.all(de['Vt0']>1e-9) and np.all(de['Vt0']<2.)
        assert all(np.array_equal(de[k],out[0][k]) for k in de if k!='Vt0')
        out.append(de)
        return out
    return both,diag
def joint_rectangle(rho):
    # integral P(-z<X<z,-z<Y<z) with standard marginal normals.
    den=np.sqrt(1-rho*rho)
    assert np.all(den>0)
    x=Z*NODES[None,:]; rg=rho[:,None]
    return Z*np.sum(WGTS[None,:] * np.exp(-x*x/2)/np.sqrt(2*np.pi)*(ndtr((Z-rg*x)/den[:,None])-ndtr((-Z-rg*x)/den[:,None])),axis=1)
def pin(y,q,a):
    e=y-q
    return np.maximum(a*e,(a-1)*e)
def group_scores(y,mu,cov):
    sig=np.sqrt(np.diagonal(cov,axis1=1,axis2=2)); assert np.all(sig>0)
    lower=mu-Z*sig;upper=mu+Z*sig
    low=y<lower[:,None,:]; high=y>upper[:,None,:]; cover=~(low|high)
    ql=pin(y,lower[:,None,:],.05);qu=pin(y,upper[:,None,:],.95)
    eq={'pinball':((ql+qu)/2).mean(axis=1),'pinball_low':ql.mean(axis=1),'pinball_high':qu.mean(axis=1),'coverage':cover.mean(axis=1),'miss_low':low.mean(axis=1),'miss_high':high.mean(axis=1),'mean_abs_err':abs(y.mean(axis=1)-mu),'width':2*Z*sig}
    a={}
    for i,n in enumerate(OUT):
        for k,v in eq.items(): a[f'{n}_{k}']=v[:,i]
    rect=cover.all(axis=2).mean(axis=1)
    rho=cov[:,0,1]/(sig[:,0]*sig[:,1]); assert np.all(np.abs(rho)<1)
    pe=joint_rectangle(rho)
    resid=(y-mu[:,None,:])/sig[:,None,:]
    dist=(resid[:,:,0]**2+resid[:,:,1]**2-2*rho[:,None]*resid[:,:,0]*resid[:,:,1])/(1-rho[:,None]**2)
    a.update(rectangle_coverage=rect,rectangle_expected=pe,rectangle_gap_signed=rect-pe,
             ellipse_coverage=(dist<=chi2.ppf(.9,df=2)).mean(axis=1),rho=rho)
    return a
def main():
    rows=[];diags=[];prior=[]
    for typ in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv');g=pd.read_csv(KIT/'data'/f'mc_train_{typ}_inputs.csv')
        sm=pd.read_csv(KIT/'data'/f'mc_samples_train_{typ}.csv').sort_values(['design_id','sample'])
        assert len(g)==80 and len(sm)==80*40 and not sm.duplicated(['design_id','sample']).any()
        assert sm.groupby('design_id').size().eq(40).all() and set(sm.design_id)==set(g.design_id)
        y=np.stack([sm.loc[sm.design_id.eq(m),OUT].to_numpy() for m in g.design_id])
        assert y.shape==(80,40,2) and np.isfinite(y).all()
        Y=y[:,:,0].var(axis=1,ddof=1)
        Ylog=y[:,:,1].var(axis=1,ddof=1)
        h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest())
        fold=np.empty(80,int);fold[np.argsort(h.to_numpy())]=np.arange(80)%4
        inv=1/(2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for k in range(4):
            held=fold==k;train=~held;sid=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(sid)&~pd.Series([tuple(x) in hk for x in d[GEO].to_numpy()],index=d.index)].copy()
            assert len(tr)==1180 and not set(map(tuple,tr[GEO].to_numpy())).intersection(hk)
            pred,kdiag=fit(tr,cols); cps=pred(g); means=np.stack([values(cp) for cp in cps])
            jac=np.empty((len(NAMES),80,2,5))
            for j,key in enumerate(KEYS):
                plus=g.copy();minus=g.copy();sd=local[key+'_nm'];plus[key]+=.1*sd;minus[key]-=.1*sd
                vp=np.stack([values(cp) for cp in pred(plus)]);vm=np.stack([values(cp) for cp in pred(minus)]);jac[:,:,:,j]=(vp-vm)/.2
            av=[]
            for m,name in enumerate(NAMES):
                geom=np.sum(jac[m,:,0,:4]**2,axis=-1)
                a=max(0.,float(np.dot(inv[train],(Y-geom)[train])/np.dot(inv[train],inv[train])))
                spread=np.sqrt(a*inv)
                cp=cps[m];plus=dict(cp,Vt0=cp['Vt0']+.1*spread);minus=dict(cp,Vt0=cp['Vt0']-.1*spread)
                jac[m,:,:,4]=(values(plus)-values(minus))/.2
                assert np.allclose(jac[m,:,0,4],spread,rtol=1e-12,atol=1e-14)
                jac[m,:,0,4]=spread
                cov=jac[m]@np.swapaxes(jac[m],1,2)
                assert np.allclose(cov[:,0,0],geom+a*inv,rtol=1e-12,atol=1e-14)
                assert np.min(np.linalg.eigvalsh(cov))>0
                score=group_scores(y[held],means[m,held],cov[held]);av.append(float(np.sqrt(a)*1000))
                for j,ix in enumerate(np.flatnonzero(held)):
                    rows.append(dict(pol=typ,fold=int(k),idx=int(ix),method=name,**{p:float(v[j]) for p,v in score.items()}))
                prior.extend([(typ,name,float(abs(np.sqrt(v/yy)-1)),float((np.sqrt(v)-np.sqrt(yy))*1000)**2,float(abs(np.sqrt(w/zz)-1)),float(np.sqrt(w)-np.sqrt(zz))**2) for v,yy,w,zz in zip(cov[held,0,0],Y[held],cov[held,1,1],Ylog[held])])
            diag=dict(pol=typ,fold=k,held_groups=int(held.sum()),train_nominal=len(tr),train_mc_groups=int(train.sum()),avt_mV_um=dict(zip(NAMES,av)),kernel=kdiag)
            diags.append(diag);print('fold',json.dumps(diag),flush=True)
    a=pd.DataFrame(rows);assert len(a)==160*len(NAMES) and a.groupby(['pol','method']).size().eq(80).all()
    cols=[k for k in a if k not in ('pol','fold','idx','method')]
    pol=a.groupby(['pol','method'])[cols].mean()
    pool=a.groupby('method')[cols].mean()
    pr=pd.DataFrame(prior,columns=['pol','method','mare','sq','log_mare','log_sq'])
    pp=pr.groupby('method').mean(numeric_only=True);pv=pr.groupby(['pol','method']).mean(numeric_only=True)
    variance={m:dict(MARE=float(pp.loc[m,'mare']),RMSE_mV=float(np.sqrt(pp.loc[m,'sq']))) for m in NAMES}
    variance_log={m:dict(MARE=float(pp.loc[m,'log_mare']),RMSE_decade=float(np.sqrt(pp.loc[m,'log_sq']))) for m in NAMES}
    ref=json.loads((HERE.parent/'latent_kernel_local'/'latent_kernel_local_aggregate.json').read_text())
    fp={}
    for m in NAMES[:2]:
        ref_pol={v['pol']:v for v in ref['per_polarity'] if v['method']==m}
        ref_sd=ref['variance_SD_pooled'][m]
        fp[m]={'pooled':max(abs(float(pool.loc[m,k])-v) for k,v in ref['pooled'][m].items()),
               'per_polarity':max(abs(float(pol.loc[(p,m),k])-ref_pol[p][k]) for p in 'np' for k in cols),
               'variance_SD':max(abs(variance[m][k]-ref_sd[k]) for k in ref_sd),
               'AVT':max(abs(a['avt_mV_um'][m]-v['avt_mV_um'][m]) for a,v in zip(diags,ref['fold_diag']))}
        assert fp[m]['pooled']<=1e-12 and fp[m]['per_polarity']<=1e-12 and fp[m]['variance_SD']<=1e-9 and fp[m]['AVT']<=1e-12,fp
    candidate='offset_RBF';gates={}
    for baseline in NAMES[:2]:
        gg={}
        for n in OUT:
            q=f'{n}_pinball';cc=f'{n}_coverage'
            gg['pooled_'+q]=bool(pool.loc[candidate,q]<=.95*pool.loc[baseline,q])
            for p in 'np':
                gg[p+'_'+q]=bool(pol.loc[(p,candidate),q]<=1.01*pol.loc[(p,baseline),q])
                gg[p+'_'+cc]=bool(abs(pol.loc[(p,candidate),cc]-.9)<=abs(pol.loc[(p,baseline),cc]-.9)+.02)
        for p in 'np':
            k='rectangle_gap_signed';gg[p+'_rectangle']=bool(abs(pol.loc[(p,candidate),k])<=abs(pol.loc[(p,baseline),k])+.02)
            gg[p+'_SD_MARE']=bool(pv.loc[(p,candidate),'mare']<=1.01*pv.loc[(p,baseline),'mare'])
            gg[p+'_SD_RMSE']=bool(np.sqrt(pv.loc[(p,candidate),'sq'])<=1.01*np.sqrt(pv.loc[(p,baseline),'sq']))
        gg['pooled_SD_MARE']=bool(pp.loc[candidate,'mare']<=.95*pp.loc[baseline,'mare'])
        gg['pooled_SD_RMSE']=bool(np.sqrt(pp.loc[candidate,'sq'])<=np.sqrt(pp.loc[baseline,'sq']))
        gates[baseline]={'checks':gg,'pass_count':sum(gg.values()),'total':len(gg),'superiority':all(gg.values())}
    # Fixed-fold paired descriptive group bootstrap, no population claim.
    bt=a.pivot(index=['pol','idx'],columns='method',values=cols);um={}
    for baseline in NAMES[:2]:
        delta=np.column_stack([bt[(k,candidate)]-bt[(k,baseline)] for k in cols]);assert len(delta)==160
        rng=np.random.default_rng(20261225);boot=[]
        for p in 'np':
            mat=delta[bt.index.get_level_values('pol')==p];boot.append(mat[rng.integers(len(mat),size=(5000,len(mat)))].mean(axis=1))
        bc=(boot[0]+boot[1])/2
        um[baseline]={k:dict(delta_mean=float(delta[:,i].mean()),lo=float(np.quantile(bc[:,i],.025)),hi=float(np.quantile(bc[:,i],.975))) for i,k in enumerate(cols)}
    out=dict(scope='Task3 offset RBF exploratory reused TRAIN eight folds; no hidden test, new MC or adoption',
             fingerprint=fp,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             lock_sha256=hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
             per_polarity=[dict(pol=i[0],method=i[1],**r.to_dict()) for i,r in pol.iterrows()],pooled=pool.to_dict('index'),
             variance_SD_pooled=variance,variance_logIon_SD_pooled=variance_log,
             variance_SD_per_polarity=[dict(pol=i[0],method=i[1],MARE=float(r['mare']),RMSE_mV=float(np.sqrt(r['sq'])),logIon_MARE=float(r['log_mare']),logIon_RMSE_decade=float(np.sqrt(r['log_sq']))) for i,r in pv.iterrows()],
             bootstrap_pooled_paired=um,fold_diag=diags,gates=gates)
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE_JSON',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':
    main()
