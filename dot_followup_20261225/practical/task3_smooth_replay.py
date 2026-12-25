"""Fixed Task3 group-held replay of direct-Ioff coordinate; no new MC."""
import sys, hashlib, numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'pilot'),str(HERE.parent/'recovered')]
from cubic_pilot import recover,offset
from root_pilot import KIT,GEO,feature_raw,shares,decode
from ioff_inverse_pilot import invert_vt
from mbcfet_kit.compact import NSH,VDD,SPEC,ids as kit_ids
sys.path.insert(0,str(HERE.parent/'bounded'))
from smooth_interval import encode,decode_smooth,bounds
r=[]; gd=[]; folds=[]
for typ in 'np':
 d=pd.read_csv(KIT/'data'/f'device_train_{typ}.csv');g=pd.read_csv(KIT/'data'/f'mc_train_{typ}_inputs.csv')
 s=pd.read_csv(KIT/'data'/f'mc_samples_train_{typ}.csv').groupby('design_id').Vtsat.agg(['var','count'])
 assert len(s)==80 and (s['count']==40).all()
 g=g.merge(s,left_on='design_id',right_index=True,validate='one_to_one').reset_index(drop=True);assert len(g)==80
 cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
 h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest())
 order=np.argsort(h.to_numpy());fold=np.empty(80,int);fold[order]=np.arange(80)%4
 area=2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6
 inv=1/area;Y=g['var'].to_numpy()
 for k in range(4):
  held=fold==k;train=~held;ids=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,GEO].to_numpy()))
  tr=d.loc[~d.design_id.isin(ids)&~pd.Series([tuple(x) in hk for x in d[GEO].to_numpy()],index=d.index)].copy()
  assert len(tr)==1180 and not set(map(tuple,tr[GEO].to_numpy())).intersection(hk)
  X=feature_raw(tr);sx=StandardScaler().fit(X);poly=PolynomialFeatures(3,include_bias=False).fit(sx.transform(X));sp=StandardScaler().fit(poly.transform(sx.transform(X)))
  f=lambda x:sp.transform(poly.transform(sx.transform(feature_raw(x))))
  z,_=recover(tr,cols);sh=shares(tr);rz=z-offset(tr,True);sz=StandardScaler().fit(rz);mod=Ridge(alpha=.1).fit(f(tr),sz.transform(rz))
  syio=StandardScaler().fit(tr[cols[14]].to_numpy()[:,None]);mlio=Ridge(alpha=.1).fit(f(tr),syio.transform(tr[cols[14]].to_numpy()[:,None]))
  L,H=bounds(decode(z,tr.W.to_numpy(),sh),kit_ids,VDD);target=encode(tr[cols[14]].to_numpy(),L,H)
  roundtrip_err=float(np.max(np.abs(decode_smooth(target,L,H)-tr[cols[14]].to_numpy())));assert roundtrip_err<1e-9
  syb=StandardScaler().fit(target[:,None]);mlb=Ridge(alpha=.1).fit(f(tr),syb.transform(target[:,None]))
  local=SPEC['variation']['local_within_die_sigma'];G=np.zeros((len(g),3));D=[];diag=[];diagb=[]
  for key in ['Lg','Tsh','W','Tis']:
   sd=local[key+'_nm']; a=g.copy();b=g.copy();a[key]+=.1*sd;b[key]-=.1*sd;C=[]
   for p in [a,b]:
    F=f(p);u=sz.inverse_transform(mod.predict(F))+offset(p,True)
    yio=syio.inverse_transform(mlio.predict(F).reshape(-1,1)).ravel()
    unew,dd=invert_vt(u,p.W.to_numpy(),sh,yio);diag.append(dd)
    if unew is None or not dd['other6_bitwise_equal']:raise RuntimeError('HOLD invalid inverse fold '+typ+str(k)+key+str(dd))
    assert np.array_equal(u[:,1:],unew[:,1:])
    lat=syb.inverse_transform(mlb.predict(F).reshape(-1,1)).ravel()
    yb=decode_smooth(lat,*bounds(decode(u,p.W.to_numpy(),sh),kit_ids,VDD))
    ub,db=invert_vt(u,p.W.to_numpy(),sh,yb);diagb.append(db)
    if ub is None or not db['other6_bitwise_equal']:raise RuntimeError('HOLD invalid B inverse fold '+typ+str(k)+key+str(db))
    assert np.array_equal(u[:,1:],ub[:,1:])
    C.append(np.column_stack([np.exp(u[:,0])-VDD*np.exp(u[:,1]),np.exp(unew[:,0])-VDD*np.exp(unew[:,1]),np.exp(ub[:,0])-VDD*np.exp(ub[:,1])]))
   C=(C[0]-C[1])/.2
   assert np.isfinite(C).all()
   B=C**2;G+=B;D.append(B)
  av=[];a0=max(0.,np.dot(inv[train],Y[train])/np.dot(inv[train],inv[train]))
  for m in range(3):
   gm=G[:,m];av.append(max(0.,np.dot(inv[train],(Y-gm)[train])/np.dot(inv[train],inv[train])))
  vals={'area':a0*inv,'ls':G[:,0]+av[0]*inv,'direct_ls':G[:,1]+av[1]*inv,'direct_fixed_oldavt':G[:,1]+av[0]*inv,'smooth_ls':G[:,2]+av[2]*inv}
  for meth,v in vals.items():
   assert np.all(np.isfinite(v)) and np.all(v>0)
   absr=np.abs(np.sqrt(v[held]/Y[held])-1);err=(np.sqrt(v[held])-np.sqrt(Y[held]))*1000;sc=.5*(np.log(v[held])+Y[held]/v[held])
   r.extend([dict(pol=typ,fold=k,method=meth,mare=m,sqerr=e**2,score=c) for m,e,c in zip(absr,err,sc)])
  for m,name in enumerate(['ls','direct_ls','smooth_ls']):
   for v in range(4):
    for j in D[v][held,m]:gd.append(dict(pol=typ,fold=k,method=name,key=['Lg','Tsh','W','Tis'][v],var_mV2=j*1e6))
   for j in G[held,m]:gd.append(dict(pol=typ,fold=k,method=name,key='total',var_mV2=j*1e6))
  fdiag=dict(pol=typ,fold=k,held=len(g[held]),nominal=len(tr),avt_mV_um=dict(area=1000*np.sqrt(a0),ls=1000*np.sqrt(av[0]),direct_ls=1000*np.sqrt(av[1]),smooth_ls=1000*np.sqrt(av[2])),G_mean_V2=np.mean(G[held],axis=0).tolist(),max_inverse_logerr=max(x['inverse_max_abs_log_error'] for x in diag),num_inversions=8*len(g),smooth_inverse_max_abs_log_error=max(x['inverse_max_abs_log_error'] for x in diagb),smooth_num_inversions=8*len(g),smooth_train_roundtrip_error=roundtrip_err,invalid=0)
  folds.append(fdiag);print(json.dumps(fdiag),flush=True)
a=pd.DataFrame(r);assert len(a)==800
metrics=a.groupby(['pol','method']).agg(MARE=('mare','mean'),RMSEsq=('sqerr','mean'),Score=('score','mean')).assign(RMSE=lambda x:np.sqrt(x.RMSEsq)).drop(columns='RMSEsq')
pm=a.groupby('method').agg(MARE=('mare','mean'),RMSEsq=('sqerr','mean'),Score=('score','mean')).assign(RMSE=lambda x:np.sqrt(x.RMSEsq)).drop(columns='RMSEsq')
gg=pd.DataFrame(gd).groupby(['pol','method','key']).agg(mean=('var_mV2','mean'),min=('var_mV2','min'),max=('var_mV2','max'))
noninf=all(metrics.loc[(p,'smooth_ls'),m]<=1.01*metrics.loc[(p,'ls'),m] for p in 'np' for m in ('MARE','RMSE'))
superior=bool(noninf and pm.loc['smooth_ls','MARE']<=.95*pm.loc['ls','MARE'] and pm.loc['smooth_ls','RMSE']<=pm.loc['ls','RMSE'])
out={'metrics':[dict(pol=i[0],method=i[1],**row.to_dict())for i,row in metrics.iterrows()],'pooled':pm.to_dict('index'),'geometry_variance_mV2':[dict(pol=i[0],method=i[1],key=i[2],**row.to_dict())for i,row in gg.iterrows()],'fold_diag':folds,'noninferior':bool(noninf),'superior':superior}
print('AGGREGATE_JSON',json.dumps(out,allow_nan=False),flush=True)
