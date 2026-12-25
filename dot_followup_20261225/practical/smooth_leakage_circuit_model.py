"""All-data smooth interval leakage-coordinate adapter; fixed tau=.1; no MC fit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from circuit_model import KIT,GEO,KEYS,shares,forward,per_errors,feature_raw,recover,offset,NSH,finalize,CP_KEYS,VDD,ids,cgg,logic_metrics,sram_metrics,GEO_SHIFTS,VAR_KEYS,LOG_IDX,R19_REPORTED
from root_pilot import decode
sys.path.insert(0,str(HERE.parent/"bounded"))
from smooth_interval import encode,decode_smooth,bounds
KIT_AREA_RECORDED={'n':.0012179886755479255,'p':.0013175146493612506};TARGET='logId_vd0.65_vg0.00'
def invert_cp(cp,log_target):
    target=np.power(10.,log_target);lo=np.full(len(target),1e-9);hi=np.full(len(target),2.)
    def off(vt):
        z=dict(cp);z['Vt0']=vt;return ids(z,0.,VDD)
    il=off(lo);ih=off(hi);invalid=(~np.isfinite(target))|(target<=0)|(~np.isfinite(il))|(~np.isfinite(ih))|(target>=il)|(target<=ih)
    if invalid.any():raise ValueError(f'{int(invalid.sum())}/{len(target)} invalid Vt0 brackets; no clipping')
    for _ in range(48):
        mid=(lo+hi)*.5;im=off(mid);go=(im>target);lo=np.where(go,mid,lo);hi=np.where(go,hi,mid)
    vt=(lo+hi)*.5;err=np.abs(np.log10(off(vt))-log_target);invalid2=(~np.isfinite(err))|(err>=1e-5)
    if invalid2.any():raise ValueError(f'{int(invalid2.sum())}/{len(target)} invalid inversion rows; no clipping')
    return vt,float(err.max())
class SmoothLeakageCircuitModel:
    def __init__(self,avt_mode='kit_area'):
        self.avt_mode=avt_mode;self.kit_area=KIT_AREA_RECORDED.copy();self.mc_diag={'source':'frozen recorded values; no MC read/refit'}
        if avt_mode=='kit_area':self.avt=self.kit_area.copy()
        elif avt_mode=='r19_reported':self.avt=R19_REPORTED.copy()
        else:raise ValueError('unknown AVT mode')
        self.m={};self.off_m={};self.fit_diag={}
        for typ in 'np':
            d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv');cols=[c for c in d if c.startswith(('logId_','Id_','Cgg_'))];assert len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]==TARGET
            x=feature_raw(d);sx=StandardScaler().fit(x);poly=PolynomialFeatures(3,include_bias=False).fit(sx.transform(x));xp=poly.transform(sx.transform(x));sp=StandardScaler().fit(xp);X=sp.transform(xp)
            z,recdiag=recover(d,cols);res=z-offset(d,True);sy=StandardScaler().fit(res);mdl=Ridge(alpha=.1).fit(X,sy.transform(res));sh=shares(d)
            y=d[TARGET].to_numpy(); L,H=bounds(decode(z,d.W.to_numpy(),sh),ids,VDD); latent=encode(y,L,H)[:,None];sio=StandardScaler().fit(latent);lmio=Ridge(alpha=.1).fit(X,sio.transform(latent));self.m[typ]=(sx,poly,sp,sy,mdl,sh);self.off_m[typ]=(sio,lmio)
            zh=sy.inverse_transform(mdl.predict(X))+offset(d,True);f0=forward(zh,d.W.to_numpy(),sh);lat=sio.inverse_transform(lmio.predict(X).reshape(-1,1)).ravel();cp=decode(zh,d.W.to_numpy(),sh);ht=decode_smooth(lat,*bounds(cp,ids,VDD));vt,e=invert_cp(cp,ht);zz=zh.copy();zz[:,0]=np.log(vt);f1=forward(zz,d.W.to_numpy(),sh)
            assert np.array_equal(zh[:,1:],zz[:,1:]) and np.max(np.abs(f1[:,14]-ht))<1e-5
            q0=per_errors(d[cols].to_numpy(),f0);q1=per_errors(d[cols].to_numpy(),f1);diag=lambda q:{'IV':float(q[0].mean()),'CV':float(q[1].mean()),'composite':float(q[2].mean()),'Ioff_p95':float(np.quantile(q[3],.95))}
            self.fit_diag[typ]={'rows':len(d),'features':X.shape[1],'anchor_train':diag(q0),'inverse_train':diag(q1),'inverse_max_abs_log_error':e,'other6_bitwise_equal':True,'recovery':recdiag}
    def __call__(self,d,typ,var=None):
        if typ not in self.m:raise ValueError('typ must be n or p')
        var={} if var is None else dict(var);extra=set(var)-VAR_KEYS
        if extra:raise ValueError('unknown variation keys: '+str(extra))
        values=[]
        for k in GEO:
            x=np.asarray(d[k],float)
            if k in GEO_SHIFTS:x=x+np.asarray(var.get(GEO_SHIFTS[k],0.),float)
            values.append(x)
        values.extend([np.asarray(var.get('dVt',0.),float),np.asarray(var.get('zvt',0.),float)]);vals=np.broadcast_arrays(*values);shape=vals[0].shape;x=np.column_stack([v.ravel() for v in vals[:8]])
        if not np.isfinite(x).all() or not np.all(x[:,LOG_IDX]>0):raise ValueError('invalid geometry log-feature input; no clipping')
        if not np.isfinite(vals[8]).all() or not np.isfinite(vals[9]).all():raise ValueError('nonfinite additive Vt offsets')
        Lg,Tsh,W=x[:,0].copy(),x[:,1].copy(),x[:,7].copy();per=2*NSH*(W+Tsh);o=np.zeros((len(x),7));o[:,3]=np.log(per);o[:,5]=np.log(per*Lg);x[:,LOG_IDX]=np.log(x[:,LOG_IDX])
        sx,poly,sp,sy,mdl,sh=self.m[typ];X=sp.transform(poly.transform(sx.transform(x)));z=sy.inverse_transform(mdl.predict(X))+o
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):a=np.exp(z)
        a[:,2]+=1
        if not np.isfinite(a).all() or np.any(a<=0) or np.any(a[:,2]<=1.):raise ValueError('invalid transformed nominal CP; no clipping')
        cp=decode(z,W,sh);sio,lmio=self.off_m[typ];latent=sio.inverse_transform(lmio.predict(X).reshape(-1,1)).ravel();logtarget=decode_smooth(latent,*bounds(cp,ids,VDD));nominal,e=invert_cp(cp,logtarget);cp['Vt0']=nominal;cp={k:np.asarray(v).reshape(shape) for k,v in cp.items()}
        cp['Vt0']=cp['Vt0']+vals[8]+vals[9]*self.avt[typ]/np.sqrt((per*Lg*1e-6).reshape(shape))
        if not np.isfinite(cp['Vt0']).all():raise ValueError('nonfinite shifted Vt0')
        return finalize(cp,W.reshape(shape))
def fit_model(avt_mode='kit_area'):return SmoothLeakageCircuitModel(avt_mode)
