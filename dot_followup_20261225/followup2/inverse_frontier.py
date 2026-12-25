"""Same complete finite held threshold audit for newly fixed leakage-coordinate model."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'frontier'))
from frontier_audit import KIT,GEO,split,process_ok,outcome,aggregate
def run():
 cells={}
 for p in 'np':
  d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv')
  a=pd.read_csv(HERE.parent/'recovered'/f'ioff_inverse_results_{p}'/'held_predictions.csv')
  for v in ('lowW','joint','random'):
   m=split(d,v);tr=d[~m];te=d[m].sort_values('design_id');proc=process_ok({k:te[k].to_numpy() for k in GEO});pc=int(proc.sum());ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();caps=np.quantile(tr.Ioff,np.arange(1,10)/10);L,H=np.log10(caps[[0,-1]])
   cell={}
   for arm in ('anchor','inverse'):
    x=a[(a.view==v)&(a.model==arm)].sort_values('design_id')
    assert np.array_equal(x.design_id,te.design_id) and x.valid.all()
    pi=x.Ion_pred.to_numpy();pl=x.Ioff_pred.to_numpy();assert np.isfinite(pi).all() and np.isfinite(pl).all() and (pi>0).all() and (pl>0).all()
    br=np.unique(np.r_[L,H,np.log10(tl[proc]),np.log10(pl[proc])]);br=br[(br>=L)&(br<=H)]
    cell[arm]={'grid':aggregate([outcome(c,ti,tl,pi,pl,proc) for c in caps],np.ones(9),pc),'continuum':aggregate([outcome(10**c,ti,tl,pi,pl,proc) for c in (br[1:]+br[:-1])/2],np.diff(br),pc)}
   cells[f'{p}_{v}']=cell
 eq={}
 for arm in ('anchor','inverse'):
  eq[arm]={}
  for scheme in ('grid','continuum'):
   xx=[v[arm][scheme] for v in cells.values()];zz={k:float(np.mean([i[k] for i in xx])) for k in xx[0] if k!='conditional_regret'};zz['conditional_regret']=zz['regret_mass']/zz['safe_mass'] if zz['safe_mass'] else None;eq[arm][scheme]=zz
 for arm in eq:
  print(arm,{k:round(100*v,5) for k,v in eq[arm]['continuum'].items() if v is not None})
 for key,cell in cells.items(): print(key,round(100*cell['anchor']['continuum']['false_selected'],5),round(100*cell['inverse']['continuum']['false_selected'],5),round(100*cell['anchor']['continuum']['safe_optimal'],5),round(100*cell['inverse']['continuum']['safe_optimal'],5))
 (HERE/'inverse_frontier_aggregate.json').write_text(json.dumps({'cells':cells,'equal_cell':eq},indent=2,allow_nan=False))
if __name__=='__main__':run()
