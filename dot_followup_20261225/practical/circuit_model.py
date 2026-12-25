import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'recovered'));sys.path.insert(0,str(HERE.parent/'pilot'))
from cubic_pilot import recover,offset
from root_pilot import KIT,GEO,KEYS,shares,forward,per_errors,feature_raw
from mbcfet_kit.compact import NSH,finalize,CP_KEYS,VDD,ids,cgg,logic_metrics,sram_metrics
R19_REPORTED={'n':.001015985,'p':.001125255}
GEO_SHIFTS={'Lg':'dLg','Tsh':'dTsh','W':'dW','Tis':'dTis'}; VAR_KEYS=set(GEO_SHIFTS.values())|{'dVt','zvt'}; LOG_IDX=[0,1,2,3,4,7]
def kit_area_avt():
    avt={}; diagnostics={}
    for typ in 'np':
        g=pd.read_csv(KIT/'data'/f'mc_train_{typ}_inputs.csv').set_index('design_id')
        s=pd.read_csv(KIT/'data'/f'mc_samples_train_{typ}.csv').groupby('design_id').Vtsat.agg(['std','count']);g=g.loc[s.index]
        assert len(s)==80 and (s['count']==40).all()
        inv=1/(2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        avt[typ]=float(np.sqrt(np.sum(s['std'].to_numpy()**2*inv)/np.sum(inv**2)));diagnostics[typ]={'groups':len(s),'draws_per_group':40}
    return avt,diagnostics
class CircuitModel:
    def __init__(self,avt_mode='kit_area'):
        self.avt_mode=avt_mode;self.kit_area,self.mc_diag=kit_area_avt()
        if avt_mode=='kit_area':self.avt=self.kit_area.copy()
        elif avt_mode=='r19_reported':self.avt=R19_REPORTED.copy()
        else:raise ValueError('Unknown AVT mode')
        self.m={};self.fit_diag={}
        for typ in 'np':
            d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv');cols=[c for c in d if c.startswith(('logId_','Id_','Cgg_'))]
            assert len(d)==1200 and d.design_id.is_unique and len(cols)==58
            x=feature_raw(d);sx=StandardScaler().fit(x);poly=PolynomialFeatures(3,include_bias=False).fit(sx.transform(x));xp=poly.transform(sx.transform(x));sp=StandardScaler().fit(xp);X=sp.transform(xp)
            z,diag=recover(d,cols);res=z-offset(d,True);sy=StandardScaler().fit(res);mdl=Ridge(alpha=.1).fit(X,sy.transform(res));sh=shares(d)
            self.m[typ]=(sx,poly,sp,sy,mdl,sh)
            zhat=sy.inverse_transform(mdl.predict(X))+offset(d,True);f=forward(zhat,d.W.to_numpy(),sh);q=per_errors(d[cols].to_numpy(),f)
            diag.update({'train_rows':len(d),'features':X.shape[1],'train_IV':float(q[0].mean()),'train_CV':float(q[1].mean()),'train_Ioff_p95':float(np.quantile(q[3],.95))});self.fit_diag[typ]=diag
    def __call__(self,d,typ,var=None):
        if typ not in self.m:raise ValueError('typ must be n or p')
        var={} if var is None else dict(var);extra=set(var)-VAR_KEYS
        if extra:raise ValueError('unknown variation keys: '+str(extra))
        values=[]
        for k in GEO:
            x=np.asarray(d[k],float)
            if k in GEO_SHIFTS:x=x+np.asarray(var.get(GEO_SHIFTS[k],0.),float)
            values.append(x)
        values.extend([np.asarray(var.get('dVt',0.),float),np.asarray(var.get('zvt',0.),float)])
        vals=np.broadcast_arrays(*values);shape=vals[0].shape;x=np.column_stack([v.ravel() for v in vals[:8]])
        if not np.isfinite(x).all() or not np.all(x[:,LOG_IDX]>0):raise ValueError('nonpositive/nonfinite geometry for log-feature model; no clipping')
        if not np.isfinite(vals[8]).all() or not np.isfinite(vals[9]).all():raise ValueError('nonfinite Vt offsets')
        Lg,Tsh,W=x[:,0].copy(),x[:,1].copy(),x[:,7].copy();per=2*NSH*(W+Tsh);o=np.zeros((len(x),7));o[:,3]=np.log(per);o[:,5]=np.log(per*Lg);x[:,LOG_IDX]=np.log(x[:,LOG_IDX])
        sx,poly,sp,sy,mdl,share=self.m[typ];X=sp.transform(poly.transform(sx.transform(x)));z=sy.inverse_transform(mdl.predict(X))+o
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):a=np.exp(z)
        a[:,2]+=1.
        if not np.isfinite(a).all() or np.any(a<=0) or np.any(a[:,2]<=1.):raise ValueError('invalid nominal CP after transformation; no clipping')
        cp={k:a[:,j].reshape(shape) for j,k in enumerate(KEYS)};cp.update({k:(a[:,4]*share[0][j]).reshape(shape) for j,k in enumerate(['Rc','Rv','Rx'])});cp.update({k:(a[:,6]*share[1][j]).reshape(shape) for j,k in enumerate(['Cgc','Cfr','Cis'])})
        cp['Vt0']=cp['Vt0']+vals[8]+vals[9]*self.avt[typ]/np.sqrt((per*Lg*1e-6).reshape(shape))
        if not np.isfinite(cp['Vt0']).all():raise ValueError('nonfinite shifted threshold')
        return finalize(cp,W.reshape(shape))
def fit_model(avt_mode='kit_area'):return CircuitModel(avt_mode)
