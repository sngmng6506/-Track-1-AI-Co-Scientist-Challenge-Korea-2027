"""Fixed descriptive nominal observations, no predictor/deployment or circuit proxy."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
KIT=next((ROOT/'track1_in/extracted').iterdir())
s=json.loads((KIT/'data/spec.json').read_text())
ks=list(s['bounds'])
lo=np.array([s['bounds'][k][0]for k in ks]);hi=np.array([s['bounds'][k][1]for k in ks]);ranges=hi-lo
ref=np.array([dict(s['reference_device'],W=20)[k]for k in ks])
steps={q['knob']:q['step']for q in s['knob_steps']}
knobs=list(steps)
signed_steps=np.array([steps.get(k,.05) for k in ks])/ranges
idx=[ks.index(k)for k in knobs]
cols={'log10_Ioff':'logId_vd0.65_vg0.00','log10_Ion':'logId_vd0.65_vg0.65','log10_lowgate':'Id_vg0.325_vd0.650','log10_Cgg':'Cgg_vd0_vg0.65'}
grids={'full':float('inf'),'r065':.65,'r075':.75,'r085':.85}
expected={'n':{'full':1184,'r065':48,'r075':107,'r085':220},'p':{'full':1179,'r065':41,'r075':109,'r085':220}}
def masks(d):
 x=d[ks].to_numpy(float); q=(x-ref)/ranges
 legal=((x>=lo)&(x<=hi)).all(1)&(s['irds']['CPP_nm']-x[:,ks.index('Lg')]-2*x[:,ks.index('Tsp')]-2>=s['process_rules']['min_contact_length_nm'])
 assert np.isfinite(x).all()
 r=np.linalg.norm(q,axis=1)
 return q,{g:legal&(r<=rr)for g,rr in grids.items()},r
def support(x):
 n=len(x)
 if n<80:return {'supported':False,'n':n,'reason':'N < 80'}
 sd=x.std(0); c=(x-x.mean(0))/sd
 z=np.column_stack([np.ones(n),c])
 cond=float(np.linalg.cond(c));rank=int(np.linalg.matrix_rank(z))
 ratio=sd/abs(signed_steps)
 ok=bool(np.isfinite(z).all() and rank==9 and cond<=10 and (ratio>=.2).all())
 return dict(supported=ok,n=n,condition_number=cond,rank=rank,min_SD_in_step_units=float(ratio.min()))
def partition(ids):
 ars=np.argsort([hashlib.sha256(str(x).encode()).hexdigest()for x in ids],kind='stable')
 folds=np.empty(len(ids),int);folds[ars]=np.arange(len(ids))%5
 return folds
def coef(x,y):
 xx=(x-x.mean(0))/x.std(0)
 z=np.column_stack([np.ones(len(xx)),xx])
 beta=np.linalg.lstsq(z,y,rcond=None)[0][1:,:]/x.std(0)[:,None]
 return beta[idx,:]*signed_steps[idx,None]
def order(a):return [knobs[i]for i in np.argsort(-np.abs(a),kind='stable')]
def for_group(x,y,ids,broad_sd,r):
 sp=support(x)
 if not sp['supported']:return {'support':sp}
 folds=partition(ids)
 ss=[support(x[folds!=i])for i in range(5)]
 if not all(q['supported']for q in ss):return dict(support={**sp,'supported':False,'reason':'delete-fold support failed'},fold_support=ss)
 a=coef(x,y); dels=np.stack([coef(x[folds!=i],y[folds!=i])for i in range(5)])
 allc=np.concatenate([a[None],dels])
 result={}
 for j,lab in enumerate(cols):
    ac=allc[:,:,j];v=a[:,j]/broad_sd[j]; dc=ac/broad_sd[j]
    ranks=order(a[:,j]);top3=set(ranks[:3])
    result[lab]={'rank_abs':ranks,'stable_top3_under_deletion':all(set(order(q)[:3])==top3 for q in dels[:,:,j]),
      'signed_step_log10':{k:float(a[i,j])for i,k in enumerate(knobs)},
      'standardized':{k:float(v[i])for i,k in enumerate(knobs)},'delete_all_range_sd':{k:[float(dc[:,i].min()),float(dc[:,i].max())]for i,k in enumerate(knobs)},
      'stable_sign':{k:bool(np.all(np.sign(dc[:,i])==np.sign(v[i]))) for i,k in enumerate(knobs)},
      'all_delete_abs_range_sd':{k:[float(np.abs(dc[:,i]).min()),float(np.abs(dc[:,i]).max())]for i,k in enumerate(knobs)}}
 return {'support':sp,'delete_min_n':min(q['n']for q in ss),'delete_max_cond':max(q['condition_number']for q in ss),'delete_min_sd_step':min(q['min_SD_in_step_units']for q in ss),
   'median_reference_normalized_L2':float(np.median(r)),'max_reference_normalized_L2':float(r.max()),
   'reference_side_fraction_le':{k:float(np.mean(x[:,i]<=0))for i,k in enumerate(ks)},
   'effects':result}
def contrast(a,b):
 if not a['support']['supported'] or not b['support']['supported']:return {'status':'ABSTAIN'}
 out={}
 for lab in cols:
    u,v=a['effects'][lab],b['effects'][lab]; reversal=[];mult=[]
    for k in knobs:
      i,j=u['standardized'][k],v['standardized'][k]
      lim0,lim1=u['all_delete_abs_range_sd'][k],v['all_delete_abs_range_sd'][k]
      if np.sign(i)!=np.sign(j) and min(lim0[0],lim1[0])>=.05 and u['stable_sign'][k] and v['stable_sign'][k]:
          reversal.append(k)
      if max(lim0[0],lim1[0])>=2*min(lim0[1],lim1[1]) and max(lim0[0],lim1[0])-min(lim0[1],lim1[1])>=.05:
          direction='local_larger' if lim1[0]>=lim0[0] else 'broad_larger'
          mult.append({'knob':k,'direction':direction})
    out[lab]={'stable_material_sign_reversals':reversal,'stable_material_magnitude_changes':mult,
    'absolute_rank_spearman':float(spearmanr([u['rank_abs'].index(k)for k in knobs],[v['rank_abs'].index(k)for k in knobs]).statistic),
    'top3_overlap':len(set(u['rank_abs'][:3])&set(v['rank_abs'][:3])),'both_top3_stable':u['stable_top3_under_deletion'] and v['stable_top3_under_deletion']}
 return out
def cmp(a,model):
 f=ROOT/'track1_private/frozen_task2_delivery_20261226'/f'TASK2_{model}_PRIVATE_DIAGNOSTIC_NOT_SUBMISSION.csv'
 tab=pd.read_csv(f); label={q['label']:q['knob']for q in s['knob_steps']}
 d=tab.assign(q=tab.knob.map(label)).set_index('q')
 out={}
 for obs,metric in [('log10_Ioff','Ioff'),('log10_Cgg','Cgg')]:
    q=d.loc[knobs,metric].to_numpy(float);assert (q>-100).all()
    pred=np.log10(1+q/100)
    v=np.array([a['effects'][obs]['signed_step_log10'][k]for k in knobs])
    out[obs]=dict(sign_matches=int(np.sum(np.sign(v)==np.sign(pred))),rank_abs_spearman=float(spearmanr(np.abs(v),np.abs(pred)).statistic),top3_overlap=len(set(order(v)[:3])&set(order(pred)[:3])))
 return out
def main():
 out={};comparisons={}
 for pol in 'np':
    path=KIT/'data'/f'device_train_{pol}.csv'
    # Scope read to defined columns, no held or extra response.
    d=pd.read_csv(path,usecols=['design_id',*ks,*cols.values()])
    assert len(d)==1200 and d.design_id.is_unique
    X,groups,r=masks(d)
    assert {g:int(v.sum())for g,v in groups.items()}==expected[pol]
    y=d[list(cols.values())].to_numpy(float);assert np.isfinite(y).all()
    assert (y[:,2:]>0).all();y[:,2:]=np.log10(y[:,2:])
    broad_sd=y[groups['full']].std(0);assert (broad_sd>0).all()
    q={g:for_group(X[m],y[m],d.design_id.to_numpy()[m],broad_sd,r[m])for g,m in groups.items()}
    contrasts={g:contrast(q['full'],q[g])for g in ('r065','r075','r085')}
    out[pol]={'groups':q,'primary_secondary_contrasts':contrasts}
    if pol=='n':
       for g in ['full','r075','r085']:
          if q[g]['support']['supported']:
             comparisons[g]={k:cmp(q[g],k)for k in ['offset_RBF','B_RBF']}
 agg=dict(scope='finite provided direct nominal observation partial association, not a predictor, isolated causal physical intervention, Ieff proxy, iso-leak FO3 or hidden score; overlapping neighborhoods and deletions descriptive',model_association=out,n_side_previous_unretuned_raw_comparators=comparisons,lock_sha256=hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (HERE/'aggregate.json').write_text(json.dumps(agg,indent=2,allow_nan=False)+'\n')
 print(json.dumps({p:{g:out[p]['groups'][g]['support']for g in grids}for p in 'np'},indent=2))
 for p in 'np':
  print(p,json.dumps(out[p]['primary_secondary_contrasts'],indent=2))
 print('n raw comparator',json.dumps(comparisons,indent=2))
if __name__=='__main__':main()
