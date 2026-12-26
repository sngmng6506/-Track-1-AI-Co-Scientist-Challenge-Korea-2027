"""One joint Gaussian likelihood fit on paired supplied observed MC covariance, no new simulation."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import brentq
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist,pdist
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
sys.dont_write_bytecode=True
P=Path.cwd();sys.path.insert(0,str(P/'track1_private'/'nominal_shared_classical_20261226'))
from baseline import r,c,curve_cols
from mbcfet_kit.compact import NSH,VDD,SPEC,ids
GEO=r.GEO;KEYS=['Lg','Tsh','W','Tis'];OUT=['Vtsat','log10_Ion'];LOCAL=SPEC['variation']['local_within_die_sigma']
N=40;DF=N-1
HERE=Path(__file__).resolve().parent
def fit(tr,cols):
    z,_=c.recover(tr,cols);sh=r.shares(tr)
    sx=StandardScaler().fit(r.feature_raw(tr));x=sx.transform(r.feature_raw(tr));pol=PolynomialFeatures(3,include_bias=False).fit(x)
    sp=StandardScaler().fit(pol.transform(x));X=sp.transform(pol.transform(x));rz=z-c.offset(tr,True)
    sc=StandardScaler().fit(rz);md=Ridge(alpha=.1).fit(X,sc.transform(rz))
    v=np.exp(z[:,0])-tr.Vth0.to_numpy();sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None]);ridge=Ridge(alpha=.1).fit(X,t)
    e=t-ridge.predict(X).reshape(-1,1);dist=pdist(x);ell=np.median(dist[dist>0])
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001;sol=cho_solve(cho_factor(K),e)
    def pred(d):
        xx=sx.transform(r.feature_raw(d));F=sp.transform(pol.transform(xx));cp=sc.inverse_transform(md.predict(F))+c.offset(d,True)
        cor=np.exp(-cdist(xx,x,'sqeuclidean')/(2*ell**2))@sol
        vv=d.Vth0.to_numpy()+sy.inverse_transform(ridge.predict(F).reshape(-1,1)+cor).ravel()
        assert np.all(np.isfinite(vv)&(vv>1e-9)&(vv<2.));cp[:,0]=np.log(vv)
        return r.decode(cp,d.W.to_numpy(),sh)
    return pred
def vals(cp):
    x=np.column_stack([cp['Vt0']-VDD*cp['dibl'],np.log10(ids(cp,VDD,VDD))]);assert np.isfinite(x).all();return x
def score(S,C):
    C=C*1e6;S=S*1e6
    sg,ld=np.linalg.slogdet(C);assert np.all(sg>0)
    return .5*(ld+np.einsum('gij,gji->g',np.linalg.inv(C),S))
def metrics(S,C):
    s=np.sqrt(np.diagonal(S,axis1=1,axis2=2));v=np.sqrt(np.diagonal(C,axis1=1,axis2=2))
    return dict(V_SD_MARE=float(np.mean(abs(v[:,0]/s[:,0]-1))),
                V_SD_RMSE_mV=float(1000*np.sqrt(np.mean((v[:,0]-s[:,0])**2))),
                Ion_SD_MARE=float(np.mean(abs(v[:,1]/s[:,1]-1))),
                Ion_SD_RMSE_dec=float(np.sqrt(np.mean((v[:,1]-s[:,1])**2))),
                predicted_rho_mean=float(np.mean(C[:,0,1]/(v[:,0]*v[:,1]))),
                joint_NLL=float(np.mean(score(S,C))),
                V_NLL=float(.5*np.mean(np.log(C[:,0,0]*1e6)+S[:,0,0]/C[:,0,0])))
def fit_likelihood(S,G,H,a0,train):
    # Scale response uniformly to mV and milli-decades for stable determinant, and a by original LS.
    S,G,H=S[train]*1e6,G[train]*1e6,H[train]*a0*1e6
    invG=np.linalg.inv(G); assert np.linalg.eigvalsh(G).min()>0
    B=invG@H
    tau=np.trace(B,axis1=1,axis2=2)
    lam=np.trace(B@invG@S,axis1=1,axis2=2)
    assert np.all(tau>0) and np.all(lam>0)
    # rank-one determinant/sherman-morrison identity; terms independent of b omitted.
    def loss(b):return .5*float(np.mean(np.log1p(b*tau)-b*lam/(1+b*tau)))
    def deriv(b):return .5*float(np.mean(tau/(1+b*tau)-lam/(1+b*tau)**2))
    upper=max(1.,1.+float(np.max((lam-tau)/(tau*tau))))
    assert deriv(upper)>0
    grid=np.linspace(0,upper,2049)
    roots=[0.,upper]
    for l,h in zip(grid[:-1],grid[1:]):
        dl,dh=deriv(l),deriv(h)
        if dl==0.:roots.append(float(l))
        if dl*dh<0.:roots.append(float(brentq(deriv,l,h,xtol=1e-13)))
    b=min(roots,key=loss)
    assert b>0 and b<upper and abs(deriv(b))<1e-8 and loss(b)<=loss(1.)+1e-12
    C=G+b*H;Z=np.linalg.inv(C)@H
    expected=.5*DF*np.trace(Z@Z,axis1=1,axis2=2)
    fisher=float(np.sum(expected))
    # Empirical-group robust score variation, model-expected bread.
    U=.5*DF*(np.trace(Z,axis1=1,axis2=2)-np.trace(Z@np.linalg.inv(C)@S,axis1=1,axis2=2))
    assert abs(U.sum())<1e-6
    se_f=.5/np.sqrt(fisher)/b
    se_s=.5*np.sqrt(np.sum(U**2))/fisher/b
    return a0*b,float(se_f),float(se_s),len(roots)-2
def main():
    records=[];ses=[];ts=time.monotonic()
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv')
        g=pd.read_csv(r.KIT/'data'/f'mc_train_{p}_inputs.csv')
        sm=pd.read_csv(r.KIT/'data'/f'mc_samples_train_{p}.csv').sort_values(['design_id','sample'])
        assert len(g)==80 and len(sm)==3200 and not sm.duplicated(['design_id','sample']).any() and set(sm.design_id)==set(g.design_id)
        assert sm.groupby('design_id').size().eq(40).all()
        y=np.stack([sm.loc[sm.design_id.eq(m),OUT].to_numpy() for m in g.design_id]);assert y.shape==(80,40,2)
        cy=y-y.mean(1,keepdims=True);S=np.einsum('gni,gnj->gij',cy,cy)/DF
        Y=y[:,:,0].var(axis=1,ddof=1)
        order=np.argsort(g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest()).to_numpy())
        f=np.empty(80,int);f[order]=np.arange(80)%4
        x=1/(2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        for k in range(4):
            held=f==k;train=~held;hids=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(hids)&~pd.Series([tuple(z) in hk for z in d[GEO].to_numpy()],index=d.index)].copy()
            assert len(tr)==1180 and train.sum()==60 and held.sum()==20
            assert not set(map(tuple,tr[GEO].to_numpy()))&hk and not set(tr.design_id)&hids
            pred=fit(tr,curve_cols(d))
            cp=pred(g)
            jj=[]
            for key in KEYS:
                a,b=g.copy(),g.copy();sd=LOCAL[key+'_nm'];a[key]+=.1*sd;b[key]-=.1*sd
                jj.append((vals(pred(a))-vals(pred(b)))/.2)
            J=np.stack(jj,axis=-1);G=J@np.swapaxes(J,1,2);geom=np.sum(J[:,0,:]**2,axis=-1)
            a=max(0.,float(np.dot(x[train],(Y-geom)[train])/np.dot(x[train],x[train])));assert a>0
            spread=np.sqrt(a*x)
            v=(vals(dict(cp,Vt0=cp['Vt0']+.1*spread))-vals(dict(cp,Vt0=cp['Vt0']-.1*spread)))/.2
            assert np.allclose(v[:,0],spread,rtol=1e-12,atol=1e-14)
            v[:,0]=spread;v=v/spread[:,None]
            H=x[:,None,None]*v[:,:,None]*v[:,None,:]
            C0=G+a*H
            m,fs,ss,nroot=fit_likelihood(S,G,H,a,train);C1=G+m*H
            assert np.linalg.eigvalsh(C0).min()>0 and np.linalg.eigvalsh(C1).min()>0
            # Original LS estimated relative AVT standard error under Gaussian-group model.
            se0=.5*np.sqrt(np.sum((x[train]*C0[train,0,0])**2)*2/DF)/np.sum(x[train]**2)/a
            se0sand=.5*np.sqrt(np.sum((x[train]*(Y[train]-C0[train,0,0]))**2))/np.sum(x[train]**2)/a
            ses.append(dict(pol=p,fold=k,ls_fisher_model_relative=float(se0),joint_fisher_model_relative=fs,ls_group_sandwich_relative=float(se0sand),joint_group_sandwich_relative=ss,root_count=nroot,relative_avt_delta=float(np.sqrt(m/a)-1)))
            z=dict(pol=p,fold=k,S=S[held],LS=C0[held],MLE=C1[held])
            records.append(z)
            mm={n:metrics(z['S'],z[n])for n in ('LS','MLE')};print('COMPLETE_FOLD',p,k,mm['LS']['V_SD_MARE'],mm['MLE']['V_SD_MARE'],flush=True)
    def merge(rs):
        return {n:metrics(np.concatenate([z['S']for z in rs]),np.concatenate([z[n]for z in rs])) for n in ('LS','MLE')}
    full=merge(records);pol={p:merge([z for z in records if z['pol']==p])for p in 'np'}
    archive={'V_SD_MARE':0.09298186904787947,'V_SD_RMSE_mV':3.045338504203123,'Ion_SD_MARE':0.09502353452352734,'Ion_SD_RMSE_dec':0.003903767751425536,'predicted_rho_mean':-0.8911635583530059}
    parity=max(abs(full['LS'][k]-v)for k,v in archive.items());assert parity<=1e-9,parity
    gate={'pooled_MARE_5pct':full['MLE']['V_SD_MARE']<=.95*full['LS']['V_SD_MARE'],'pooled_RMSE_nonincrease':full['MLE']['V_SD_RMSE_mV']<=full['LS']['V_SD_RMSE_mV']}
    for p in 'np':
        for k in ('V_SD_MARE','V_SD_RMSE_mV','Ion_SD_MARE','Ion_SD_RMSE_dec'):
            gate[p+'_'+k+'_nonharm']=pol[p]['MLE'][k]<=1.01*pol[p]['LS'][k]
        gate[p+'_joint_NLL_material']=pol[p]['LS']['joint_NLL']-pol[p]['MLE']['joint_NLL']>=.02
    out=dict(scope='One paired joint restricted Gaussian covariance MLE vs exact archived offset_RBF residual LS, 8 historical group folds 160 observed groups 6400 draws; not H6 exact recipe, population truth, official scorer or adoption.',held_groups=160,observed_draws=6400,archived_metric_max_abs_parity=parity,pooled=full,polarity=pol,fold_wins={k:int(sum(merge([z])['MLE'][k]<merge([z])['LS'][k] for z in records))for k in ('V_SD_MARE','V_SD_RMSE_mV','Ion_SD_MARE','Ion_SD_RMSE_dec','joint_NLL','V_NLL')},relative_se_summary={k:{'mean':float(np.mean([z[k]for z in ses])),'min':float(np.min([z[k]for z in ses])),'max':float(np.max([z[k]for z in ses]))} for k in ses[0]if k not in ('pol','fold')},gates=gate,all_pass=all(gate.values()),adoption=False,wall_seconds=time.monotonic()-ts)
    (HERE/'aggregate.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print('RESULT',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
