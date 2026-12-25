"""Observed TRAIN input-only direction support around immutable risk-first16."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'sram_supported_pool'))
from pool import KIT,DEV_KEYS,BOUNDS,KEYS,transform
from mbcfet_kit.compact import SPEC,process_ok
FKEYS=[k for k in DEV_KEYS if k!='Vth0']+['Wn','Wp']
VTH_NEAR=.025
VTH_CONTROL=.005
HIGH=.45
MIN_PAIRS=10

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(x):
 x=np.asarray(x)
 return {'min':int(x.min()),'median':float(np.median(x)),'max':int(x.max())}
def greed(cand,ii,jj,nui,ratio,ids):
 cand=np.flatnonzero(cand); order=np.lexsort((ids[jj[cand]],ids[ii[cand]],abs(ratio[cand]-1),nui[cand]))
 used=set();n=0
 for k in cand[order]:
  i=int(ii[k]);j=int(jj[k])
  if i in used or j in used:continue
  used.update((i,j));n+=1
 return n

def main():
 for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
  dg,p=line.split(maxsplit=1);assert sha(HERE/p)==dg
 prior=json.loads((ROOT/'task2_observed_offset/aggregate.json').read_text())['cells']
 old={(v['polarity'],v['knob'],v['view']):v for v in prior}
 z=np.load(ROOT/'logic_supported_search/private_shortlist.npz',allow_pickle=False)
 X=z['x'];V=z['Vth0'];assert tuple(z['keys'])==tuple(FKEYS) and X.shape==(16,8)
 bounds=np.array([BOUNDS[k] for k in KEYS]);span=np.diff(bounds,axis=1).ravel();vix=KEYS.index('Vth0')
 steps=[(r['knob'],float(r['step']),'official') for r in SPEC['knob_steps']]+[('W',1.,'task4_small_W')]
 results={}
 for pol in 'np':
  d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv',usecols=['design_id']+KEYS).sort_values('design_id').reset_index(drop=True)
  assert len(d)==1200 and d.design_id.is_unique
  x=d[KEYS].to_numpy(float);ids=d.design_id.to_numpy()
  legal=((x>=bounds[:,0])&(x<=bounds[:,1])).all(1)&process_ok(dict(zip(KEYS,x.T)))
  a=np.column_stack([V if k=='Vth0' else X[:,FKEYS.index('W'+pol)] if k=='W' else X[:,FKEYS.index(k)] for k in KEYS])
  assert a.shape==(16,8)
  f=transform(x);mu=f.mean(0);sd=f.std(0);assert (sd>0).all()
  t=(f-mu)/sd;u=(transform(a)-mu)/sd
  D=cdist(t,t);np.fill_diagonal(D,np.inf);q=float(np.quantile(D.min(1),.9))
  near=(cdist(t,u)<=q+1e-12)&legal[:,None]&(abs(x[:,vix,None]-a[None,:,vix])<=VTH_NEAR+1e-12)
  ii,jj=np.triu_indices(len(x),1);delta=(x[jj]-x[ii])/span
  # One pair must be jointly near the same frozen anchor, not just near the union.
  pair_anchor=near[ii]&near[jj]
  local=pair_anchor.any(1)
  exact_threshold=abs(x[jj,vix]-x[ii,vix])<=VTH_CONTROL+1e-12
  rows={}
  for key,step,kind in steps:
   j=KEYS.index(key);target=abs(delta[:,j]);other=np.delete(delta,j,axis=1)
   ratio=target*span[j]/abs(step);nui=np.linalg.norm(other,axis=1)
   size=(ratio>=.5)&(ratio<=1.5)
   pair_legal=legal[ii]&legal[jj]
   controlled=size&pair_legal&(other==0).all(1)
   old_gate=size&pair_legal&(abs(other).max(1)<=.15)&(nui<=.25)&(nui<=target)
   high_gate=old_gate&(x[ii,vix]>=HIGH)&(x[jj,vix]>=HIGH)
   glob=greed(old_gate,ii,jj,nui,ratio,ids);high=greed(high_gate,ii,jj,nui,ratio,ids)
   if kind=='official':
    oldrec=old[(pol,key,'all_legal')]
    assert int(old_gate.sum())==oldrec['eligible_pairs'] and glob==oldrec['disjoint_pairs'] and int(legal.sum())==oldrec['legal_rows']
    if key=='Tsh':
     oldrec=old[(pol,key,'Tsh_highVth')]
     assert int(high_gate.sum())==oldrec['eligible_pairs'] and high==oldrec['disjoint_pairs']
   sub={}
   for lab,filt in [('anchor_local',old_gate&local),('anchor_local_vth_le_5mV',old_gate&local&exact_threshold)]:
    # Distinct matches within each local option; no cross-arm independence claim.
    disjoint=greed(filt,ii,jj,nui,ratio,ids)
    a_count=np.array([greed(filt&pair_anchor[:,k],ii,jj,nui,ratio,ids) for k in range(16)])
    sub[lab]={'eligible_pairs':int(filt.sum()),'disjoint_pairs':disjoint,'qualified':disjoint>=MIN_PAIRS,
              'anchors_with_any_disjoint_pair':int((a_count>0).sum()),'anchors_with_min10_disjoint':int((a_count>=MIN_PAIRS).sum()),
              'per_anchor_disjoint_pair_count_stats':stats(a_count)}
   label=key if kind=='official' else 'W_small'
   rows[label]={'official_step':kind=='official','globally_exact_controlled_pairs':int(controlled.sum()),
         'legacy_all_legal_eligible_pairs':int(old_gate.sum()),'legacy_all_legal_disjoint_pairs':glob,
         'highVth_45_eligible_pairs':int(high_gate.sum()),'highVth_45_disjoint_pairs':high,
         **sub}
  results[pol]={'legal_rows':int(legal.sum()),'anchors':16,'anchor_q90_distance':q,
       'local_train_union_rows':int(near.any(1).sum()),'local_train_rows_per_anchor_stats':stats(near.sum(0)),
       'any_anchor_paired_candidate_rows':int(np.sum(near.sum(0)>=2)),'knobs':rows}
  print(pol,'local rows',results[pol]['local_train_union_rows'],'per anchor',results[pol]['local_train_rows_per_anchor_stats'],
     [(k,v['legacy_all_legal_disjoint_pairs'],v['highVth_45_disjoint_pairs'],v['anchor_local']['disjoint_pairs'],v['anchor_local_vth_le_5mV']['disjoint_pairs']) for k,v in rows.items()],flush=True)
 out={'scope':'TRAIN input geometries only, immutable risk-first16 anchors, no labels or fits or new designs; approximate local data availability not causal or model safety. Same prior 16 Task2 official/highTsh matching count fingerprints exact.',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'polarity':results}
 (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
