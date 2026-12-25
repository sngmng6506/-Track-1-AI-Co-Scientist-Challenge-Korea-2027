"""Task3 conditional Vtsat variance propagation; frozen offset;
only group-level aggregate output, no raw or fitted parameters."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
from scipy.stats import norm,qmc
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'pilot'),str(HERE.parent/'recovered')]
from root_pilot import KIT,GEO,feature_raw
from mbcfet_kit.compact import NSH,VDD,SPEC,BOUNDS
KEYS=['Lg','Tsh','W','Tis']
local=SPEC['variation']['local_within_die_sigma']
seeds=(2026122601,2026122602)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def nominal_heads(tr):
    x=feature_raw(tr);sx=StandardScaler().fit(x);xs=sx.transform(x)
    poly=PolynomialFeatures(3,include_bias=False).fit(xs);sp=StandardScaler().fit(poly.transform(xs))
    def design(d):
        u=sx.transform(feature_raw(d));return u,sp.transform(poly.transform(u))
    _,xx=design(tr)
    dibl=(tr.Vtlin.to_numpy()-tr.Vtsat.to_numpy())/.6
    vt=tr.Vtlin.to_numpy()+.05*dibl
    # Exactly same root recovery expressions and log->exp coordinate.
    v=np.exp(np.log(vt))-tr.Vth0.to_numpy()
    sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None]);ridge=Ridge(alpha=.1).fit(xx,t)
    dist=pdist(xs);ell=np.median(dist[dist>0]);K=np.exp(-cdist(xs,xs,'sqeuclidean')/(2*ell*ell));K.flat[::len(K)+1]+=.001
    sol=cho_solve(cho_factor(K),t-ridge.predict(xx).reshape(-1,1))
    ld=np.log(dibl)[:,None];sdb=StandardScaler().fit(ld);rdb=Ridge(alpha=.1).fit(xx,sdb.transform(ld))
    def pred(d):
        out=[]
        for i in range(0,len(d),1024):
            dd=d.iloc[i:i+1024];u,X=design(dd)
            H=np.exp(-cdist(u,xs,'sqeuclidean')/(2*ell*ell))
            z=dd.Vth0.to_numpy()+sy.inverse_transform(ridge.predict(X).reshape(-1,1)+H@sol).ravel()
            D=np.exp(sdb.inverse_transform(rdb.predict(X).reshape(-1,1)).ravel())
            assert np.isfinite(z).all() and ((z>1e-9)&(z<2)).all() and np.isfinite(D).all() and (D>0).all()
            out.append(np.exp(np.log(z))-VDD*D)
        return np.concatenate(out)
    return pred
def invarea(g):return 1/(2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
def moments(pred,g,tape):
    n=len(tape);a=np.repeat(g[GEO].to_numpy(float),n,axis=0)
    for j,k in enumerate(KEYS):a[:,GEO.index(k)]+=np.tile(tape[:,j]*local[k+'_nm'],len(g))
    assert np.isfinite(a).all() and (a[:,[0,1,2,3,4,7]]>0).all()
    df=pd.DataFrame(a,columns=GEO);v=pred(df).reshape(len(g),n);inv=invarea(df).reshape(len(g),n)
    box=np.zeros((len(g),n),bool)
    for k in KEYS:
        o=df[k].to_numpy().reshape(len(g),n);lo,hi=BOUNDS[k];box|=(o<lo)|(o>hi)
    assert (inv>0).all()
    return {'v512':v[:,:512],'v1024':v,'x512':inv[:,:512],'x1024':inv,'box':box.mean()}
def fit_var(y,geom,inv,train):
    a=max(0.,float(np.dot(inv[train],(y-geom)[train])/np.dot(inv[train],inv[train])))
    v=geom+a*inv;assert (v>0).all() and np.isfinite(v).all()
    return v,a
def metrics(v,y):
    assert (v>0).all() and (y>0).all()
    return dict(MARE=float(np.mean(abs(np.sqrt(v/y)-1))),RMSE_mV=float(1000*np.sqrt(np.mean((np.sqrt(v)-np.sqrt(y))**2))),variance_log_score=float(np.mean(np.log(v)+y/v)))
def main():
    tape=[norm.ppf(qmc.Sobol(4,scramble=True,seed=s).random_base2(10)) for s in seeds]
    assert all(np.isfinite(t).all() for t in tape)
    ref=json.load(open(HERE.parent/'vt_offset_task3'/'aggregate.json'))
    arms=('FD','tape1','tape2','pooled1024','pooled512')
    records={p:{m:[] for m in arms} for p in 'np'};folds=[];max_avt=0
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv');g=pd.read_csv(KIT/'data'/f'mc_train_{p}_inputs.csv')
        sm=pd.read_csv(KIT/'data'/f'mc_samples_train_{p}.csv').sort_values(['design_id','sample'])
        ys=np.stack([sm.loc[sm.design_id.eq(i),'Vtsat'].to_numpy() for i in g.design_id]);assert ys.shape==(80,40)
        y=ys.var(axis=1,ddof=1)
        h=[hashlib.sha256(('ASK2027-task3-variance-v1:'+str(i)).encode()).hexdigest() for i in g.design_id]
        fold=np.empty(80,int);fold[np.argsort(h)]=np.arange(80)%4
        for k in range(4):
            held=fold==k;train=~held;sid=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(sid)&~pd.Series([tuple(x) in hk for x in d[GEO].to_numpy()],index=d.index)].copy()
            assert len(tr)==1180 and not set(map(tuple,tr[GEO].to_numpy())).intersection(hk)
            pred=nominal_heads(tr);grad=[]
            for j,key in enumerate(KEYS):
                plus=g.copy();minus=g.copy();sd=local[key+'_nm'];plus[key]+=.1*sd;minus[key]-=.1*sd
                grad.append((pred(plus)-pred(minus))/.2)
            gv=np.sum(np.asarray(grad)**2,axis=0);inv=invarea(g)
            fd,a=fit_var(y,gv,inv,train)
            old=next(z for z in ref['fold_diag'] if z['pol']==p and z['fold']==k)['avt_mV_um']['offset_RBF']
            max_avt=max(max_avt,abs(1000*np.sqrt(a)-old));assert abs(1000*np.sqrt(a)-old)<1e-8
            mm=[moments(pred,g,t) for t in tape]
            geom_inv={'FD':(gv,inv)}
            for z,m in enumerate(mm):geom_inv['tape'+str(z+1)]=(m['v1024'].var(axis=1),m['x1024'].mean(axis=1))
            for n in (512,1024):
                vv=np.concatenate([m['v'+str(n)] for m in mm],axis=1)
                xx=np.concatenate([m['x'+str(n)] for m in mm],axis=1)
                geom_inv['pooled'+str(n)]=(vv.var(axis=1),xx.mean(axis=1))
            row={'polarity':p,'fold':k,'box_exit_pct':100*float(np.mean([m['box'] for m in mm])),'arms':{}}
            for m,(ge,iv) in geom_inv.items():
                v,av=fit_var(y,ge,iv,train);records[p][m].append((v[held],y[held]))
                row['arms'][m]=metrics(v[held],y[held])|{'mean_geometry_variance_mV2':float(np.mean(ge[held])*1e6),'mean_inv_area_ratio_vs_FD':float(np.mean(iv[held]/inv[held]))}
            folds.append(row);print(p,k,row['arms']['FD']['MARE'],row['arms']['pooled1024']['MARE'],flush=True)
    summ={p:{} for p in ('n','p','pooled')}
    for p in summ:
        for m in arms:
            rec=records[p][m] if p!='pooled' else records['n'][m]+records['p'][m]
            vv=np.concatenate([x[0] for x in rec]);yy=np.concatenate([x[1] for x in rec]);summ[p][m]=metrics(vv,yy)
    b=ref['variance_SD_pooled']['offset_RBF'];assert abs(summ['pooled']['FD']['MARE']-b['MARE'])<1e-8 and abs(summ['pooled']['FD']['RMSE_mV']-b['RMSE_mV'])<1e-8
    oldpol={z['pol']:z for z in ref['variance_SD_per_polarity'] if z['method']=='offset_RBF'}
    for p in 'np':
        assert abs(summ[p]['FD']['MARE']-oldpol[p]['MARE'])<1e-8 and abs(summ[p]['FD']['RMSE_mV']-oldpol[p]['RMSE_mV'])<1e-8
    gates={}
    for m in arms[1:]:
        g={'pooled_mare_5pct_gain':summ['pooled'][m]['MARE']<=.95*summ['pooled']['FD']['MARE'],'pooled_rmse_nonincrease':summ['pooled'][m]['RMSE_mV']<=summ['pooled']['FD']['RMSE_mV']}
        for p in 'np':
            for met in ('MARE','RMSE_mV'):g[p+'_'+met]=summ[p][m][met]<=1.01*summ[p]['FD'][met]
        gates[m]=g
    spread=max(abs(summ['pooled'][m]['MARE']-summ['pooled']['pooled1024']['MARE']) for m in ('tape1','tape2','pooled512'))
    result=dict(scope='Same observed 160 groups; QMC conditional Vtsat geometry moments only, no circuit or actual score, no adoption',prior_max_fold_AVT_delta_mV_um=max_avt,prior_FD_pooled_fingerprint_abs_diff={k:abs(summ['pooled']['FD'][k]-b[k]) for k in b},seeds=seeds,modeled_geometry_memberships=8*80*2*1024,folds=folds,summary=summ,gates=gates,numeric_MARE_spread=spread,numeric_gate=bool(spread<=.0005),source_sha256=sha(__file__),lock_sha256=sha(HERE/'LOCK.md'))
    (HERE/'public_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summ),flush=True)
if __name__=='__main__':main()
