"""Exact historical offset_RBF reconstruction from public safe source recipe.
Restores original fivefold TRAIN split; no hidden/test or model checkpoints.
"""
import os,sys,hashlib
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
ROOT=Path.cwd()/'public_recovered'
sys.path[:0]=[str(ROOT/'pilot'),str(ROOT/'recovered')]
import root_pilot as r,cubic_pilot as c
POS=np.r_[29:36,37:44]
def need(x,m='validation failed'):
    if not bool(x):raise ValueError(m)
def folds(d,p):
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
    a=np.empty(len(d),int);a[order]=np.arange(len(d))%5
    need(np.array_equal(np.bincount(a),np.full(5,240)),'fold sizes')
    return a
def curve_cols(d):
    a=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];need(len(a)==58,'curve columns');return a
def exact_offset(tr,hx,cols,z=None):
    """Same components as historical B_RBF base + exact scalar anchored offset head.
    Omits unused old inverse-Ioff head, which is overwritten at coordinate 0.
    """
    if z is None:z,_=c.recover(tr,cols)
    sx=StandardScaler().fit(r.feature_raw(tr));x=sx.transform(r.feature_raw(tr));xh=sx.transform(r.feature_raw(hx))
    pol=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(pol.transform(x));X=sp.transform(pol.transform(x));Xh=sp.transform(pol.transform(xh))
    rz=z-c.offset(tr,True);sc=StandardScaler().fit(rz);md=Ridge(alpha=.1).fit(X,sc.transform(rz))
    cp=sc.inverse_transform(md.predict(Xh))+c.offset(hx,True)
    v=np.exp(z[:,0])-tr.Vth0.to_numpy();sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None]);ridge=Ridge(alpha=.1).fit(X,t)
    trend=ridge.predict(Xh).reshape(-1,1);e=t-ridge.predict(X).reshape(-1,1);dist=pdist(x);ell=np.median(dist[dist>0])
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001;sol=cho_solve(cho_factor(K),e)
    cor=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))@sol
    vt=hx.Vth0.to_numpy()+sy.inverse_transform(trend+cor).ravel()
    need(np.all(np.isfinite(vt)&(vt>1e-9)&(vt<2.)),'threshold domain')
    cp[:,0]=np.log(vt);sh=r.shares(tr)
    return cp,r.forward(cp,hx.W.to_numpy(),sh),sh
def errors(y,z):
    return np.column_stack([abs(y[:,:28]-z[:,:28]).mean(1),(abs(y[:,POS]-z[:,POS])/y[:,POS]).mean(1),
        (abs(y[:,44:]-z[:,44:])/y[:,44:]).mean(1),abs(y[:,14]-z[:,14]),np.maximum(y[:,14]-z[:,14],0)])
def compatibility(f):
    positive=np.r_[29:36,37:58];valid=np.isfinite(f).all(1)&(f[:,[28,36]]==0).all(1)&(f[:,positive]>0).all(1)
    need(valid.all(),'invalid output')
    tol=1e-10;lg=np.log10(f[:,positive]);d0=lg[:,:7];d1=lg[:,7:14];cv=lg[:,14:];vv={}
    def count(k,v):vv[k]=int(np.any(v < -tol,axis=1).sum())
    count('IdVg_lowVd_decrease',np.diff(f[:,:14],axis=1));count('IdVg_highVd_decrease',np.diff(f[:,14:28],axis=1))
    count('IdVd_halfVg_decrease',np.diff(d0,axis=1));count('IdVd_fullVg_decrease',np.diff(d1,axis=1));count('CggVg_decrease',np.diff(cv,axis=1))
    count('IdVg_crossVd_inverted',f[:,14:28]-f[:,:14]);count('IdVd_crossVg_inverted',d1-d0)
    e=abs(np.log10(f[:,43])-f[:,27])
    return {'invalid':int((~valid).sum()),'negative_increment_rows':vv,'same_bias_endpoint_gt_1e_8_rows':int((e>1e-8).sum()),'same_bias_endpoint_max_abs_decades':float(e.max())}
def metrics(y,f,err=None):
    if err is None:err=errors(y,f)
    m={'IdVg_decade':float(err[:,0].mean()),'IdVd_relative':float(err[:,1].mean()),'Cgg_relative':float(err[:,2].mean()),
    'p95_Ioff':float(np.quantile(err[:,3],.95)),'p95_Ioff_optimism':float(np.quantile(err[:,4],.95)),'compatibility':compatibility(f)}
    m['illustrative_linear_score']=float(100*np.maximum(0.,1.-err[:,:3].mean(0)/np.array([.1,.1,.1])).mean())
    m['thresholds']={}
    for v in (3e-9,6e-9):
        a=y[:,14]<=np.log10(v);b=f[:,14]<=np.log10(v)
        m['thresholds'][str(v)]={'true_safe':int(a.sum()),'predicted_safe':int(b.sum()),'false_safe':int((b&~a).sum()),'false_abstain':int((a&~b).sum())}
    return m
