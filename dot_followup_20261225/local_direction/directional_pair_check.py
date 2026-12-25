"""Input-only matched nominal secants from existing held model predictions."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(P/'pilot'))
import root_pilot as r
views=['lowW','joint','random'];axes=['Lg','Tsh'];pairs={};info={}
for pol in 'np':
 d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv',usecols=['design_id']+r.GEO);assert len(d)==1200 and d.design_id.is_unique
 for v in views:
  h=r.split(d,v);tr=d.loc[~h];te=d.loc[h].sort_values('design_id');a=r.feature_raw(tr);mn=a.min(0);span=a.max(0)-mn;assert (span>0).all();X=(r.feature_raw(te)-mn)/span;ii,jj=np.triu_indices(len(X),1);D=X[jj]-X[ii];L2=np.linalg.norm(D,axis=1);ids=te.design_id.to_numpy()
  for axis in axes:
   k=r.GEO.index(axis);target=abs(D[:,k]);other=np.linalg.norm(np.delete(D,k,axis=1),axis=1);cand=np.flatnonzero((target>=.05)&(target>=other)&(L2<=.5));o=np.lexsort((ids[jj[cand]],ids[ii[cand]],L2[cand]));used=set();chosen=[]
   for t in cand[o]:
    i,j=int(ii[t]),int(jj[t])
    if i in used or j in used:continue
    used|={i,j};chosen.append(int(t))
   chosen=np.asarray(chosen,dtype=int);orient=D[chosen,k]>0;i=np.where(orient,ii[chosen],jj[chosen]);j=np.where(orient,jj[chosen],ii[chosen]);assert len(np.r_[i,j])==len(set(np.r_[i,j])) and np.all(X[j,k]>X[i,k]);pairs[pol,v,axis]=(ids[i],ids[j],target[chosen]);inf=lambda u:[float(u.min()),float(np.median(u)),float(u.max())] if len(u) else None
   info[pol,v,axis]=dict(held=len(X),eligible_pairs=len(cand),disjoint_pairs=len(chosen),target_delta_range=inf(target[chosen]),other_l2_range=inf(other[chosen]),total_l2_range=inf(L2[chosen]),other_over_target_range=inf(other[chosen]/target[chosen]));print('LOCKED_COUNT',pol,v,axis,json.dumps(info[pol,v,axis]),flush=True)
# All matches fixed before labels/predictions.
R=[]
for pol in 'np':
 d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv',usecols=['design_id','logId_vd0.65_vg0.00']).set_index('design_id');assert d.index.is_unique
 sources={'anchor':(P/'recovered'/f'cubic_results_{pol}'/'held_predictions.csv','recovered_carrier'),'unbounded':(P/'recovered'/f'ioff_inverse_results_{pol}'/'held_predictions.csv','inverse'),'smooth':(P/'bounded'/f'smooth_{pol}'/'held_predictions.csv','smooth')};F={}
 for arm,(path,tag) in sources.items():
  z=pd.read_csv(path,usecols=['design_id','view','model','Ioff_pred','valid']);z=z[z.model==tag].set_index(['view','design_id']);assert z.index.is_unique and z.valid.all() and np.all(np.isfinite(z.Ioff_pred)&(z.Ioff_pred>0));F[arm]=z
 for v in views:
  ref=F['anchor'].loc[v].index;assert all(set(z.loc[v].index)==set(ref) for z in F.values())
  for axis in axes:
   i,j,dx=pairs[pol,v,axis];rec={'polarity':pol,'view':v,'axis':axis,**info[pol,v,axis]};assert len(ref)==rec['held'] and set(np.r_[i,j])<=set(ref)
   if len(i)<10:rec['status']='ABSTAIN_INSUFFICIENT';R.append(rec);continue
   y=d.loc[j].iloc[:,0].to_numpy()-d.loc[i].iloc[:,0].to_numpy();assert np.isfinite(y).all() and np.all(dx>0);expected=-1 if axis=='Lg' else 1;sy=np.sign(y);rec.update(status='COMPLETE',observed={'mean_delta':float(y.mean()),'mean_abs_delta':float(abs(y).mean()),'median_delta':float(np.median(y)),'expected_n':int(np.sum(sy==expected)),'tie_n':int(np.sum(sy==0))},models={})
   for arm,z in F.items():
    w=z.loc[v].Ioff_pred;yp=np.log10(w.loc[j].to_numpy())-np.log10(w.loc[i].to_numpy());e=yp-y;sg=np.sign(yp);validcorr=np.std(y)>0 and np.std(yp)>0
    rec['models'][arm]=dict(mean_delta=float(yp.mean()),bias=float(e.mean()),MAE_delta=float(np.mean(abs(e))),RMSE_delta=float(np.sqrt(np.mean(e**2))),secant_MAE=float(np.mean(abs(e/dx))),sign_accuracy=float(np.mean(sg==sy)),sign_agree_nonzero_n=int(np.sum((sg==sy)&(sy!=0))),sign_denom_nonzero=int(np.sum(sy!=0)),pred_ties=int(np.sum(sg==0)),expected_n=int(np.sum(sg==expected)),Pearson=float(np.corrcoef(y,yp)[0,1]) if validcorr else None,Spearman=float(spearmanr(y,yp).statistic) if validcorr else None)
   R.append(rec)
summary={}
for axis in [*axes,'all']:
 rs=[t for t in R if t['status']=='COMPLETE' and (axis=='all' or t['axis']==axis)];out={'cells':len(rs),'matched_pairs':sum(t['disjoint_pairs'] for t in rs)}
 if rs:
  out['observed_expected_fraction_equalcell']=float(np.mean([t['observed']['expected_n']/t['disjoint_pairs'] for t in rs]));out['models']={arm:{metric:float(np.mean([t['models'][arm][metric] for t in rs])) for metric in ['MAE_delta','secant_MAE','sign_accuracy','Pearson','Spearman']} for arm in F};out['B_better_than_anchor_MAE_cells']=sum(t['models']['smooth']['MAE_delta']<t['models']['anchor']['MAE_delta'] for t in rs);out['B_better_than_anchor_sign_cells']=sum(t['models']['smooth']['sign_accuracy']>t['models']['anchor']['sign_accuracy'] for t in rs);out['B_tied_anchor_sign_cells']=sum(t['models']['smooth']['sign_accuracy']==t['models']['anchor']['sign_accuracy'] for t in rs)
 summary[axis]=out
out={'results':R,'summary':summary};print(json.dumps(out,allow_nan=False,indent=2));(Path(__file__).resolve().parent/'directional_pair_aggregate.json').write_text(json.dumps(out,allow_nan=False,indent=2))
