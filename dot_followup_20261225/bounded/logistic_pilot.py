"""Same fixed six views and curve/decision gates; normalized logistic interval head."""
import sys,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'recovered'),str(HERE.parent/'pilot'),str(HERE.parent/'frontier')]
import root_pilot as r
import cubic_pilot as c
from ioff_inverse_pilot import invert_vt
from frontier_audit import outcome,aggregate
from logistic_interval import encode,decode_smooth,bounds
from mbcfet_kit.compact import ids,VDD,process_ok
def run(p):
 d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
 old=json.load(open(c.HERE/f'ioff_inverse_results_{p}/metrics.json'));rr={};frames=[]
 for view in ('lowW','joint','random'):
  h=r.split(d,view);tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
  assert not set(tr.design_id)&set(te.design_id)
  s=StandardScaler().fit(r.feature_raw(tr));poly=PolynomialFeatures(3,include_bias=False).fit(s.transform(r.feature_raw(tr)));sp=StandardScaler().fit(poly.transform(s.transform(r.feature_raw(tr))));f=lambda x:sp.transform(poly.transform(s.transform(r.feature_raw(x))))
  X=f(tr);Xh=f(te);z,_=c.recover(tr,cols);sh=r.shares(tr);rz=z-c.offset(tr,True);sz=StandardScaler().fit(rz);model=Ridge(alpha=.1).fit(X,sz.transform(rz));base=sz.inverse_transform(model.predict(Xh))+c.offset(te,True)
  b0,row0=r.score(te,r.forward(base,te.W.to_numpy(),sh),base,sh,cols,tr);a=old[view]['anchor'];prev=old[view]['candidate'];assert abs(b0['IV']-a['IV'])<1e-12
  try:
   L,H=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);y=tr[cols[14]].to_numpy()
   target=encode(y,L,H);assert np.max(abs(decode_smooth(target,L,H)-y))<1e-9
   sm=StandardScaler().fit(target[:,None]);m=Ridge(alpha=.1).fit(X,sm.transform(target[:,None]));lat=sm.inverse_transform(m.predict(Xh).reshape(-1,1)).ravel()
   LH=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD);ynew=decode_smooth(lat,*LH);new,di=invert_vt(base,te.W.to_numpy(),sh,ynew)
   if new is None:raise ValueError("inverse failed: "+str(di))
  except ValueError as e:
   rr[view]={'status':'HOLD','reason':str(e)};print(p,view,rr[view],flush=True);continue
  assert di['other6_bitwise_equal'];nm,row1=r.score(te,r.forward(new,te.W.to_numpy(),sh),new,sh,cols,tr)
  strict={k:nm[k]<=1.05*prev[k] for k in ('IV','CV','p95_Ioff')};strict['valid']=nm['invalid']==0
  oldgate=dict(valid=nm['invalid']==0,edge_IV=nm['IV']<=.95*a['IV'] if view!='random' else None,edge_Ioff=nm['p95_Ioff']<=.95*a['p95_Ioff'] if view!='random' else None,edge_CV=nm['CV']<=1.05*a['CV'] if view!='random' else None,random_comp=nm['composite']<=1.02*a['composite'] if view=='random' else None)
  proc=process_ok({k:te[k].to_numpy() for k in r.GEO});ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]])
  front={}
  for arm,row in [('anchor',row0),('logistic',row1)]:
   pi=row[4];pl=row[5];br=np.unique(np.r_[lo,hi,np.log10(tl[proc]),np.log10(pl[proc])]);br=br[(br>=lo)&(br<=hi)]
   front[arm]={'grid':aggregate([outcome(t,ti,tl,pi,pl,proc) for t in caps],np.ones(9),int(proc.sum())), 'continuum':aggregate([outcome(10**t,ti,tl,pi,pl,proc) for t in (br[1:]+br[:-1])/2],np.diff(br),int(proc.sum()))}
   frames.append(pd.DataFrame(dict(design_id=te.design_id,view=view,model=arm,IV=row[0],CV=row[1],composite=row[2],Ioff_error=row[3],Ion_pred=row[4],Ioff_pred=row[5],valid=row[6])))
  rr[view]={'status':'COMPLETE','candidate':nm,'strict_gate':strict,'anchor_gate':oldgate,'curve_pass':all(strict.values()) and all(x for x in oldgate.values() if x is not None),'direct_ratios':{k:nm[k]/prev[k] for k in ('IV','CV','p95_Ioff')},'inverse':di,'frontier':front}
  print(p,view,rr[view]['direct_ratios'],rr[view]['curve_pass'],flush=True)
 out=HERE/f'logistic_{p}';out.mkdir(exist_ok=True);(out/'metrics.json').write_text(json.dumps(rr,allow_nan=False,indent=2))
 if frames:pd.concat(frames).to_csv(out/'held_predictions.csv',index=False)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--polarity',choices=list('np'),required=True);run(ap.parse_args().polarity)
