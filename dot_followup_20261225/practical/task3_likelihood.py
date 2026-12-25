"""Task3 locked in-memory reproduction, archived after completion; no MC or hidden data.

Run from the practical directory with:
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python task3_likelihood.py
Requires separately obtained official starter kit and sibling recovery/nominal helper scripts.
The original executed Python body follows unchanged. Only fold-/polarity-level
aggregate summaries are printed; the per-observation error array stays in memory.
"""
import sys,hashlib, numpy as np,pandas as pd
from pathlib import Path
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
sys.path[:0]=['../pilot','../recovered']
from cubic_pilot import recover,offset
from root_pilot import KIT,GEO,feature_raw
from mbcfet_kit.compact import NSH,VDD,SPEC
r=[]
for typ in 'np':
 d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv'); g=pd.read_csv(KIT/'data'/f'mc_train_{typ}_inputs.csv')
 samples=pd.read_csv(KIT/'data'/f'mc_samples_train_{typ}.csv');s=samples.groupby('design_id').Vtsat.agg(['var','count']);assert len(s)==80 and (s['count']==40).all();g=g.merge(s,left_on='design_id',right_index=True,validate='one_to_one').reset_index(drop=True);assert len(g)==80
 cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58
 h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest()); order=np.argsort(h.to_numpy());fold=np.empty(80,int);fold[order]=np.arange(80)%4
 area=2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6;inv=1/area;Y=g['var'].to_numpy()
 for k in range(4):
  held=fold==k;train=~held;ids=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,GEO].to_numpy()));tr=d.loc[~d.design_id.isin(ids)&~pd.Series([tuple(x) in hk for x in d[GEO].to_numpy()],index=d.index)].copy();assert len(tr)==1180 and not set(map(tuple,tr[GEO].to_numpy())).intersection(hk)
  X=feature_raw(tr);sx=StandardScaler().fit(X);poly=PolynomialFeatures(3,include_bias=False).fit(sx.transform(X));sp=StandardScaler().fit(poly.transform(sx.transform(X)));f=lambda x:sp.transform(poly.transform(sx.transform(feature_raw(x))))
  z,_=recover(tr,cols);rz=z-offset(tr,True);sz=StandardScaler().fit(rz);mod=Ridge(alpha=.1).fit(f(tr),sz.transform(rz))
  def vtsat(x):
   u=sz.inverse_transform(mod.predict(f(x)))+offset(x,True);return np.exp(u[:,0])-VDD*np.exp(u[:,1])
  G=np.zeros(len(g));
  local=SPEC['variation']['local_within_die_sigma'];
  for key in ['Lg','Tsh','W','Tis']:
   sd=local[key+'_nm']; a=g.copy();b=g.copy();a[key]+=0.1*sd;b[key]-=0.1*sd;G+=(vtsat(a)-vtsat(b))**2/0.2**2
  a_ls=max(0.,np.dot(inv[train],(Y-G)[train])/np.dot(inv[train],inv[train]));a0=max(0.,np.dot(inv[train],Y[train])/np.dot(inv[train],inv[train]));upper=4*np.max(Y[train]*area[train]);
  def lik(t):
   v=G[train]+upper*t*inv[train]
   return .5*np.mean(np.log(v)+Y[train]/v) if np.all(v>0) else np.inf
  m=minimize_scalar(lik,bounds=(0,1),method='bounded',options={'xatol':1e-13,'maxiter':2000});vv=[0,m.x,1];t=min(vv,key=lik);al=upper*t;assert m.success and t>0
  # Independent grid diagnostic only; no refitting variants.
  grid=np.linspace(0,1,1001);minerr=min(map(lik,grid))-lik(t)
  print('FOLD',typ,k,'nominal train',len(tr),'a_area a_ls a_ml',a0,a_ls,al,'AVT_mV_um',1000*np.sqrt(a0),1000*np.sqrt(a_ls),1000*np.sqrt(al),'lik improvement train',lik(a_ls/upper)-lik(t),'grid no better',minerr,flush=True)
  vals={'area':a0*inv,'ls':G+a_ls*inv,'lik':G+al*inv}
  for meth,y in vals.items():
   assert np.all(np.isfinite(y)) and np.all(y>0)
   absr=np.abs(np.sqrt(y[held]/Y[held])-1);err=(np.sqrt(y[held])-np.sqrt(Y[held]))*1000;sc=.5*(np.log(y[held])+Y[held]/y[held]);
   r.extend([dict(pol=typ,fold=k,method=meth,mare=m,sqerr=e**2,score=c) for m,e,c in zip(absr,err,sc)])
a=pd.DataFrame(r);assert len(a)==480;print('per polarity');print(a.groupby(['pol','method']).agg(MARE=('mare','mean'),RMSEsq=('sqerr','mean'),Score=('score','mean')).assign(RMSE=lambda x:np.sqrt(x.RMSEsq)).drop(columns='RMSEsq').to_string());print('pooled');print(a.groupby('method').agg(MARE=('mare','mean'),RMSEsq=('sqerr','mean'),Score=('score','mean')).assign(RMSE=lambda x:np.sqrt(x.RMSEsq)).drop(columns='RMSEsq').to_string());
