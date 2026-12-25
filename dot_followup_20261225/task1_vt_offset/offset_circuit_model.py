"""Exploratory full-training work-function offset adapter; NOT adopted.

Same Vt0-minus-input-Vth0 scalar Ridge + KRR as vt_offset.py.
The frozen B carrier supplies the other six reduced physical CP coordinates.
Variation contract: construct strict nominal Vt0 at perturbed geometry first;
then apply dVt and Pelgrom zvt shifts exactly as B, with no threshold clipping.
No hidden labels/MC fit, model weights serialization, or candidate choice.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'practical'))
import smooth_leakage_circuit_model as b
ALPHA=.1
LAMBDA=.001
CROSS_CHUNK=2048

def need(cond,msg):
    if not bool(cond):raise ValueError(msg)

class OffsetCircuitModel(b.SmoothLeakageCircuitModel):
    def __init__(self,avt_mode='kit_area'):
        super().__init__(avt_mode)
        self.offset_m={}
        self.offset_diag={}
        for p in 'np':
            d=pd.read_csv(b.KIT/'data'/f'device_train_{p}.csv')
            cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
            need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]==b.TARGET,'full train schema')
            sx,poly,sp,_,_,_=self.m[p]
            x=sx.transform(b.feature_raw(d));X=sp.transform(poly.transform(x))
            z,_=b.recover(d,cols)
            # Match the root experiment: recover train labels only, regress
            # the offset in volts, using the known input Vth0 as an anchor.
            v=np.exp(z[:,0])-d.Vth0.to_numpy()
            sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None])
            ridge=Ridge(alpha=ALPHA).fit(X,t)
            e=t-ridge.predict(X).reshape(-1,1)
            need(e.shape==(1200,1) and np.isfinite(e).all(),'scalar offset residual shape')
            dist=pdist(x);pos=dist[dist>0]
            need(len(pos)>0 and np.isfinite(pos).all(),'invalid train pair distances')
            ell=float(np.median(pos))
            K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=LAMBDA
            sol=cho_solve(cho_factor(K),e)
            self.offset_m[p]=(sy,ridge,x.copy(),ell,sol.copy())
            self.offset_diag[p]={'rows':len(d),'features':x.shape[1],'ell':ell,
                'alpha':ALPHA,'lambda':LAMBDA,'train_scalar_residual_rms_standardized':float(np.sqrt(np.mean(e**2))),
                'normal_equation_max_abs_residual':float(np.max(abs(K@sol-e))),
                'kernel_support_bytes':int(x.nbytes+sol.nbytes),'cross_chunk':CROSS_CHUNK}

    def offset_correction(self,xh,typ):
        _,_,x,ell,sol=self.offset_m[typ]
        need(xh.ndim==2 and xh.shape[1]==x.shape[1] and np.isfinite(xh).all(),'invalid cross-kernel input')
        out=np.empty((len(xh),1))
        for i in range(0,len(xh),CROSS_CHUNK):
            j=min(i+CROSS_CHUNK,len(xh))
            H=cdist(xh[i:j],x,'sqeuclidean')
            np.negative(H,out=H);H/=2*ell**2;np.exp(H,out=H)
            out[i:j]=H@sol
        need(np.isfinite(out).all(),'invalid cross-kernel offset')
        return out

    def __call__(self,d,typ,var=None):
        if typ not in self.m:raise ValueError('typ must be n or p')
        var={} if var is None else dict(var)
        extra=set(var)-b.VAR_KEYS
        if extra:raise ValueError('unknown variation keys: '+str(extra))
        values=[]
        for k in b.GEO:
            x=np.asarray(d[k],float)
            if k in b.GEO_SHIFTS:x=x+np.asarray(var.get(b.GEO_SHIFTS[k],0.),float)
            values.append(x)
        values.extend([np.asarray(var.get('dVt',0.),float),np.asarray(var.get('zvt',0.),float)])
        vals=np.broadcast_arrays(*values);shape=vals[0].shape;x=np.column_stack([v.ravel() for v in vals[:8]])
        need(len(x)>0 and np.isfinite(x).all() and np.all(x[:,b.LOG_IDX]>0),'invalid geometry log-feature input; no clipping')
        need(np.isfinite(vals[8]).all() and np.isfinite(vals[9]).all(),'nonfinite additive Vt offsets')
        Lg,Tsh,W=x[:,0].copy(),x[:,1].copy(),x[:,7].copy()
        vth0=x[:,b.GEO.index('Vth0')].copy()
        per=2*b.NSH*(W+Tsh)
        o=np.zeros((len(x),7));o[:,3]=np.log(per);o[:,5]=np.log(per*Lg)
        x[:,b.LOG_IDX]=np.log(x[:,b.LOG_IDX])
        sx,poly,sp,sy,mdl,sh=self.m[typ]
        xh=sx.transform(x);X=sp.transform(poly.transform(xh));z=sy.inverse_transform(mdl.predict(X))+o
        sv,rd,*_=self.offset_m[typ]
        nominal=vth0+sv.inverse_transform(rd.predict(X).reshape(-1,1)+self.offset_correction(xh,typ)).ravel()
        need(np.isfinite(nominal).all() and np.all((nominal>1e-9)&(nominal<2.)),'HOLD strict nominal threshold domain; no clipping')
        # Exact log-coordinate reconstruction of the root held-view arm.
        z[:,0]=np.log(nominal)
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):a=np.exp(z)
        a[:,2]+=1
        need(np.isfinite(a).all() and np.all(a>0) and np.all(a[:,2]>1.),'invalid transformed nominal CP; no clipping')
        cp=b.decode(z,W,sh)
        need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.)),'HOLD strict decoded threshold domain; no clipping')
        cp={k:np.asarray(v).reshape(shape) for k,v in cp.items()}
        cp['Vt0']=cp['Vt0']+vals[8]+vals[9]*self.avt[typ]/np.sqrt((per*Lg*1e-6).reshape(shape))
        # Preserve the variation semantics: strict domain on nominal Vt0,
        # no nominal-domain clipping/reinversion of shifted threshold.
        need(np.isfinite(cp['Vt0']).all(),'nonfinite shifted Vt0')
        return b.finalize(cp,W.reshape(shape))

def fit_model(avt_mode='kit_area'):
    return OffsetCircuitModel(avt_mode)
