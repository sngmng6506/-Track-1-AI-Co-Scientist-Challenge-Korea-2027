"""All-training B_RBF adapter; exploratory only, not a selected candidate.

Exact fixed latent_kernel.py learner: unchanged B carrier and standardized
scalar latent ridge, RBF correction on training residual, median lengthscale,
lambda=.001. Strict log-domain/nominal Vt bounds and original kit inversion.
Chunk cross-kernel matrix to limit memory without selecting or approximating
training supports. No test input, MC fit, clipping or model adoption.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'practical'))
import smooth_leakage_circuit_model as b
from smooth_interval import bounds,encode,decode_smooth
ALPHA=.1; LAMBDA=.001
CROSS_CHUNK=2048

def need(cond,msg):
    if not bool(cond):raise ValueError(msg)

class HybridCircuitModel(b.SmoothLeakageCircuitModel):
    def __init__(self,avt_mode='kit_area'):
        super().__init__(avt_mode)
        self.kernel_m={}
        self.kernel_diag={}
        for p in 'np':
            # Refit no B component: use its already frozen full-training
            # feature mapping, carrier recovery shares and latent ridge.
            d=pd.read_csv(b.KIT/'data'/f'device_train_{p}.csv')
            cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
            need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]==b.TARGET,'full-train schema')
            sx,poly,sp,sy,mdl,sh=self.m[p]
            x=sx.transform(b.feature_raw(d));X=sp.transform(poly.transform(x))
            z,_=b.recover(d,cols)
            L,H=bounds(b.decode(z,d.W.to_numpy(),sh),b.ids,b.VDD)
            y=d[b.TARGET].to_numpy();t=encode(y,L,H)
            need(np.max(np.abs(decode_smooth(t,L,H)-y))<1e-9,'train smooth target roundtrip')
            ys,head=self.off_m[p]
            target=ys.transform(t[:,None])
            e=target-head.predict(X).reshape(-1,1)
            need(e.shape==(1200,1) and np.isfinite(e).all(),'train scalar residual shape')
            distances=pdist(x,'euclidean');pos=distances[distances>0]
            need(len(pos)>0 and np.isfinite(pos).all(),'train distance scale')
            ell=float(np.median(pos))
            K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2))
            K.flat[::len(K)+1]+=LAMBDA
            sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True)
            self.kernel_m[p]=(x.copy(),ell,sol.copy())
            self.kernel_diag[p]={'rows':len(d),'features':x.shape[1],'ell':ell,'lambda':LAMBDA,'alpha':ALPHA,
                'train_residual_rms_standardized':float(np.sqrt(np.mean(e**2))),
                'normal_equation_max_abs_residual':float(np.max(np.abs(K@sol-e))),
                'kernel_support_bytes':int(x.nbytes+sol.nbytes),
                'cross_chunk':CROSS_CHUNK}

    def latent_correction(self,xh,typ):
        x,ell,sol=self.kernel_m[typ]
        need(xh.ndim==2 and xh.shape[1]==x.shape[1] and np.isfinite(xh).all(),'invalid cross-kernel input')
        result=np.empty((len(xh),1),dtype=float)
        for i in range(0,len(xh),CROSS_CHUNK):
            j=min(len(xh),i+CROSS_CHUNK)
            # Same expression as prelocked held-view implementation.
            # In-place operations cap allocation at one distance/kernel block.
            H=cdist(xh[i:j],x,'sqeuclidean')
            np.negative(H,out=H);H/=2*ell**2;np.exp(H,out=H)
            result[i:j]=H@sol
        need(np.isfinite(result).all(),'invalid cross-kernel residual')
        return result

    def __call__(self,d,typ,var=None):
        if typ not in self.m:raise ValueError('typ must be n or p')
        var={} if var is None else dict(var);extra=set(var)-b.VAR_KEYS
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
        per=2*b.NSH*(W+Tsh);o=np.zeros((len(x),7));o[:,3]=np.log(per);o[:,5]=np.log(per*Lg)
        x[:,b.LOG_IDX]=np.log(x[:,b.LOG_IDX])
        sx,poly,sp,sy,mdl,sh=self.m[typ]
        xh=sx.transform(x);X=sp.transform(poly.transform(xh));z=sy.inverse_transform(mdl.predict(X))+o
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):a=np.exp(z)
        a[:,2]+=1
        need(np.isfinite(a).all() and np.all(a>0) and np.all(a[:,2]>1.),'invalid transformed nominal CP; no clipping')
        cp=b.decode(z,W,sh);sio,lmio=self.off_m[typ]
        latent=sio.inverse_transform(lmio.predict(X).reshape(-1,1)+self.latent_correction(xh,typ)).ravel()
        L,H=bounds(cp,b.ids,b.VDD);logtarget=decode_smooth(latent,L,H)
        need(np.all(np.isfinite(logtarget)&(L<logtarget)&(logtarget<H)),'strict log endpoint violation')
        nominal,e=b.invert_cp(cp,logtarget)
        need(np.all(np.isfinite(nominal)&(nominal>1e-9)&(nominal<2.)) and np.isfinite(e) and e<1e-5,'strict nominal Vt0 or inversion closure violation')
        # Do not recompute any other CP, and never re-invert after local shift.
        cp['Vt0']=nominal;cp={k:np.asarray(v).reshape(shape) for k,v in cp.items()}
        cp['Vt0']=cp['Vt0']+vals[8]+vals[9]*self.avt[typ]/np.sqrt((per*Lg*1e-6).reshape(shape))
        need(np.isfinite(cp['Vt0']).all(),'nonfinite shifted Vt0')
        return b.finalize(cp,W.reshape(shape))

def fit_model(avt_mode='kit_area'):return HybridCircuitModel(avt_mode)
