"""Additional input-defined geometry holdouts, same fixed recipes; no blind claims."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parent/x) for x in ('recovered','pilot','frontier')]
import root_pilot as r,cubic_pilot as c
from ioff_inverse_pilot import invert_vt
from smooth_interval import encode,decode_smooth,bounds
from frontier_audit import outcome,aggregate
from mbcfet_kit.compact import ids,VDD,process_ok
def main():
 result={}
 for p in 'np':
  d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];masks={'highW':d.W>=d.W.quantile(.8),'opposite_joint':(d.Lg>=d.Lg.quantile(.7))&(d.Tsh<=d.Tsh.quantile(.3))};assert min(m.sum() for m in masks.values())>=30
  for v,h in masks.items():
   tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();assert set(tr.design_id).isdisjoint(te.design_id)
   s=StandardScaler().fit(r.feature_raw(tr));p3=PolynomialFeatures(3,include_bias=False).fit(s.transform(r.feature_raw(tr)));sp=StandardScaler().fit(p3.transform(s.transform(r.feature_raw(tr))));f=lambda x:sp.transform(p3.transform(s.transform(r.feature_raw(x))))
   X=f(tr);Xh=f(te);z,_=c.recover(tr,cols);sh=r.shares(tr);rz=z-c.offset(tr,True);sz=StandardScaler().fit(rz);model=Ridge(alpha=.1).fit(X,sz.transform(rz));base=sz.inverse_transform(model.predict(Xh))+c.offset(te,True)
   A,row0=r.score(te,r.forward(base,te.W.to_numpy(),sh),base,sh,cols,tr);metrics={'anchor':A};rows={'anchor':row0};L,H=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);LH=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD);y=tr[cols[14]].to_numpy();assert np.all(L<y) and np.all(y<H)
   for mode in ('unbounded','B'):
    target=y if mode=='unbounded' else encode(y,L,H);ys=StandardScaler().fit(target[:,None]);head=Ridge(alpha=.1).fit(X,ys.transform(target[:,None]));lat=ys.inverse_transform(head.predict(Xh).reshape(-1,1)).ravel();yp=lat if mode=='unbounded' else decode_smooth(lat,*LH)
    assert np.all(np.isfinite(yp)) and np.all(LH[0]<yp) and np.all(yp<LH[1]);new,di=invert_vt(base,te.W.to_numpy(),sh,yp);assert new is not None and di['other6_bitwise_equal'];metrics[mode],rows[mode]=r.score(te,r.forward(new,te.W.to_numpy(),sh),new,sh,cols,tr)
   B=metrics['B'];U=metrics['unbounded'];gates={k:B[k]<=1.05*U[k] for k in ('IV','CV','p95_Ioff')};gates.update(anchor_IV=B['IV']<=.95*A['IV'],anchor_Ioff=B['p95_Ioff']<=.95*A['p95_Ioff'],anchor_CV=B['CV']<=1.05*A['CV'],valid=B['invalid']==0)
   proc=process_ok({k:te[k].to_numpy() for k in r.GEO});ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]]);front={}
   for mode in ('anchor','unbounded','B','fallback'):
    row=rows['B' if mode=='fallback' else mode];pi,pl=row[4],row[5];api,apl=row0[4],row0[5]
    def ev(th):return outcome(th,ti,tl,api,apl,proc) if mode=='fallback' and not (proc&(pl<=th)).any() else outcome(th,ti,tl,pi,pl,proc)
    br=np.r_[lo,hi,np.log10(tl[proc]),np.log10(pl[proc])];br=np.r_[br,np.log10(apl[proc])] if mode=='fallback' else br;br=np.unique(br[(br>=lo)&(br<=hi)]);mid=10**((br[1:]+br[:-1])/2)
    front[mode]={'grid':aggregate([ev(th) for th in caps],np.ones(9),int(proc.sum())),'continuum':aggregate([ev(th) for th in mid],np.diff(br),int(proc.sum()))}
    if mode=='fallback':
     front[mode]['effective_fallback_grid']=sum(not (proc&(pl<=th)).any() and (proc&(apl<=th)).any() for th in caps)
     front[mode]['effective_fallback_mass']=float(sum(w for th,w in zip(mid,np.diff(br)/(hi-lo)) if not (proc&(pl<=th)).any() and (proc&(apl<=th)).any()))
   result[f'{p}_{v}']={'train':len(tr),'held':len(te),'metrics':metrics,'curve_gates':gates,'frontier':front}
 print(json.dumps(result,indent=2,allow_nan=False));(HERE/'additional_views_aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
