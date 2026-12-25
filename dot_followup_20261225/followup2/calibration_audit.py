"""Train-only cross-fit leakage padding. Heuristic, not conformal certification."""
import sys,hashlib,math,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'recovered'))
sys.path.insert(0,str(HERE.parent/'pilot'))
sys.path.insert(0,str(HERE.parent/'frontier'))
from cubic_pilot import recover,offset
from root_pilot import KIT,GEO,shares,forward,feature_raw,decode,split,process_ok,CP_KEYS
from frontier_audit import outcome,aggregate
def run():
 frozen={}; masks={}
 for t in 'np':
  path=KIT/'data'/f'device_train_{t}.csv'; geo=pd.read_csv(path,usecols=['design_id',*GEO]); masks[t]={v:split(geo,v) for v in ('lowW','joint','random')}
  for v,mask in masks[t].items():
   tr=pd.read_csv(path,skiprows=(1+np.flatnonzero(mask)).tolist()); assert set(tr.design_id)==set(geo.loc[~mask,'design_id'])
   cols=[c for c in tr if c.startswith(('logId_','Id_','Cgg_'))]; n=len(tr)
   order=sorted(range(n),key=lambda i:hashlib.sha256(('ASK2027-Ioff-cal-v1:'+str(tr.design_id.iloc[i])).encode()).hexdigest()); fold=np.empty(n,int); fold[order]=np.arange(n)%5; oof=np.full(n,np.nan)
   for j in range(5):
    it=fold!=j; iv=~it; a=tr.loc[it]; b=tr.loc[iv]; assert not set(a.design_id)&set(b.design_id)
    s=StandardScaler().fit(feature_raw(a));p=PolynomialFeatures(3,include_bias=False).fit(s.transform(feature_raw(a))); q=StandardScaler().fit(p.transform(s.transform(feature_raw(a)))); feat=lambda d:q.transform(p.transform(s.transform(feature_raw(d))))
    z,_=recover(a,cols); r=z-offset(a,True); sz=StandardScaler().fit(r); model=Ridge(alpha=.1).fit(feat(a),sz.transform(r)); zz=sz.inverse_transform(model.predict(feat(b)))+offset(b,True); sh=shares(a); f=forward(zz,b.W.to_numpy(),sh); cp=decode(zz,b.W.to_numpy(),sh)
    assert np.isfinite(f).all() and (f[:,28]==0).all() and (f[:,36]==0).all() and all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in CP_KEYS) and (cp['n']>=1).all()
    oof[iv]=f[:,14]
   assert np.isfinite(oof).all(); e=np.log10(tr.Ioff.to_numpy())-oof; rank=math.ceil(.95*(n+1)); assert rank<=n
   m=max(0.,np.sort(e)[rank-1]); frozen[f'{t}_{v}']={'margin':float(m),'multiplier':float(10**m),'n':n,'rank':rank,'qs':np.quantile(tr.Ioff,np.arange(1,10)/10).tolist(),'oof_exceed':float(np.mean(e>m))}
 print('FROZEN',json.dumps(frozen),flush=True)
 results={}
 for t in 'np':
  d=pd.read_csv(KIT/'data'/f'device_train_{t}.csv'); a=pd.read_csv(HERE.parent/'recovered'/f'cubic_results_{t}'/'held_predictions.csv'); a=a[a.model=='recovered_carrier']
  for v,mask in masks[t].items():
   k=f'{t}_{v}';z=frozen[k]; h=a[a.view==v].sort_values('design_id'); te=d.loc[mask].sort_values('design_id');assert np.array_equal(h.design_id,te.design_id) and h.valid.all();proc=process_ok({key:te[key].to_numpy() for key in GEO}); ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();pi=h.Ion_pred.to_numpy();thr=np.asarray(z['qs']);L,H=np.log10(thr[[0,-1]]); pc=int(proc.sum());cell={}
   for name,mul in [('anchor',1),('calibrated',z['multiplier'])]:
    pl=h.Ioff_pred.to_numpy()*mul;grid=[outcome(c,ti,tl,pi,pl,proc) for c in thr];bp=np.unique(np.r_[L,H,np.log10(tl[proc]),np.log10(pl[proc])]);bp=bp[(bp>=L)&(bp<=H)]; mids=10**((bp[:-1]+bp[1:])/2);rows=[outcome(c,ti,tl,pi,pl,proc) for c in mids];cell[name]=dict(grid=aggregate(grid,np.ones(9),pc),continuum=aggregate(rows,np.diff(bp),pc),under=float(np.mean(np.log10(tl)-np.log10(pl)>0)))
   results[k]=cell
 eq={}
 for name in ('anchor','calibrated'):
  eq[name]={}
  for mode in ('grid','continuum'):
   rr=[x[name][mode] for x in results.values()];zz={k:float(np.mean([x[k] for x in rr])) for k in rr[0] if k!='conditional_regret'};zz['conditional_regret']=zz['regret_mass']/zz['safe_mass'] if zz['safe_mass'] else None;eq[name][mode]=zz
 out={'frozen':frozen,'cells':results,'equal_cell':eq}; (HERE/'calibration_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)); print(json.dumps(eq,indent=2))
if __name__=='__main__':run()
