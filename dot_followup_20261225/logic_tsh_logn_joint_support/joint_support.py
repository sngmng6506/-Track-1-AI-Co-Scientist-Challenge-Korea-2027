"""H4c fixed geometry-only joint and logN interventions; no Vth choice."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'logic_tsh_minus_support'),str(ROOT/'logic_anchor_direction_support')]
import tsh_support as ts
from direction_support import greed,VTH_NEAR,VTH_CONTROL,HIGH,MIN_PAIRS
from pool import KIT,BOUNDS,KEYS,transform
from mbcfet_kit.compact import process_ok
FKEYS=ts.KEYS
I=KEYS.index('Tsh');J=KEYS.index('logN');VIX=KEYS.index('Vth0')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def legal(Y):
 box=np.array([BOUNDS.get(k,BOUNDS['W']) for k in FKEYS])
 b=((Y>=box[:,0])&(Y<=box[:,1])).all(1)
 p=process_ok({k:Y[:,i] for i,k in enumerate(FKEYS) if k not in ('Wn','Wp')})
 return b,p

def flips(a):
 z={}
 for name,u,v in a:
  z[name]={'both_pass':int((u&v).sum()),'old_pass_new_fail':int((u&~v).sum()),'old_fail_new_pass':int((~u&v).sum()),'both_fail':int((~u&~v).sum())}
 return z

def paired(base,alt):
 _,b7,b8,bw,bs=base;_,v7,v8,vw,vs=alt
 return {'support':flips([('7D',b7,v7),('8D_original_Vth',b8,v8),('8D_any_common_Vth',bw,vw),('classA',bs<=.75,vs<=.75),('classB',bs<=.35,vs<=.35)]),
         'box_exit_delta_pp_stats':ts.stats(100*(vs-bs))}

def joint_pair_availability(X,V):
 box=np.array([BOUNDS[k] for k in KEYS]);span=np.diff(box,axis=1).ravel()
 out={}
 for pol in 'np':
  d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv',usecols=['design_id']+KEYS).sort_values('design_id').reset_index(drop=True)
  assert len(d)==1200 and d.design_id.is_unique
  x=d[KEYS].to_numpy(float);ids=d.design_id.to_numpy()
  ok=((x>=box[:,0])&(x<=box[:,1])).all(1)&process_ok(dict(zip(KEYS,x.T)))
  a=ts.design(X,V,pol);f=transform(x);mu=f.mean(0);sd=f.std(0)
  t=(f-mu)/sd;z=(transform(a)-mu)/sd
  D=cdist(t,t);np.fill_diagonal(D,np.inf);q=float(np.quantile(D.min(1),.9))
  near=(cdist(t,z)<=q+1e-12)&ok[:,None]&(abs(x[:,VIX,None]-a[None,:,VIX])<=VTH_NEAR+1e-12)
  ii,jj=np.triu_indices(len(x),1);delta=(x[jj]-x[ii])/span
  A=delta[:,I]*span[I];B=delta[:,J]*span[J]
  # One oriented simultaneous direction; reversing endpoints changes both signs.
  signed=(A*B<0)
  ratio=np.stack([abs(A)/.5,abs(B)/.2],1)
  target=np.linalg.norm(delta[:,[I,J]],axis=1)
  other=np.delete(delta,[I,J],axis=1);nui=np.linalg.norm(other,axis=1)
  pair_ok=ok[ii]&ok[jj]
  step=((ratio>=.5)&(ratio<=1.5)).all(1)&signed&pair_ok
  gate=step&(abs(other).max(1)<=.15)&(nui<=.25)&(nui<=target)
  frozen_ratio=1+np.linalg.norm(ratio-1,axis=1)
  high=gate&(x[ii,VIX]>=HIGH)&(x[jj,VIX]>=HIGH)
  pa=near[ii]&near[jj];loc=gate&pa.any(1)
  ctrl=loc&(abs(x[ii,VIX]-x[jj,VIX])<=VTH_CONTROL+1e-12)
  summary={'global_exact_controlled_pairs':int((step&(other==0).all(1)).sum())}
  for k,g in [('global_approximate',gate),('global_highVth',high),('local_anchor',loc),('local_anchor_vth_le5mV',ctrl)]:
   n=greed(g,ii,jj,nui,frozen_ratio,ids)
   summary[k]={'eligible_pairs':int(g.sum()),'disjoint_pairs':n,'qualified':n>=MIN_PAIRS}
   if k.startswith('local'):
    a_count=np.array([greed(g&pa[:,j],ii,jj,nui,frozen_ratio,ids) for j in range(16)])
    summary[k]['anchors_with_any_pair']=int((a_count>0).sum())
    summary[k]['anchors_with_min10_disjoint']=int((a_count>=MIN_PAIRS).sum())
  out[pol]=summary
 return out

def main():
 for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
  dg,p=line.split(maxsplit=1);assert sha(HERE/p)==dg
 z=np.load(ROOT/'logic_supported_search/private_shortlist.npz',allow_pickle=False);X=z['x'];V=z['Vth0']
 assert tuple(z['keys'])==tuple(FKEYS) and X.shape==(16,8)
 params=ts.setup()
 original=ts.analyze(X,V,params);assert original[0]['nn']['7']['both']==16 and original[0]['nn']['8']['both']==14
 T=X.copy();T[:,FKEYS.index('Tsh')]-=.5
 l=X.copy();l[:,FKEYS.index('logN')]+=.2
 j=T.copy();j[:,FKEYS.index('logN')]+=.2
 prior=json.loads((ROOT/'logic_tsh_minus_support/aggregate.json').read_text())
 tb,tp=legal(T);tok=tb&tp;assert int(tok.sum())==prior['legal']==12
 tvo=ts.analyze(T[tok],V[tok],params);assert tvo[0]==prior['variant_legal']
 result={}
 for mode,Y in [('logN_plus_.2',l),('Tsh_minus_.5_logn_plus_.2',j)]:
  b,p=legal(Y);ok=b&p
  assert np.array_equal(Y[:,[FKEYS.index('Wn'),FKEYS.index('Wp')]],X[:,[FKEYS.index('Wn'),FKEYS.index('Wp')]])
  r={'total':16,'legal':int(ok.sum()),'nominal_bounds_pass':int(b.sum()),'nominal_process_pass':int(p.sum())}
  if np.any(ok):
   base=ts.analyze(X[ok],V[ok],params)
   alt=ts.analyze(Y[ok],V[ok],params)
   r.update(base=base[0],variant=alt[0],paired=paired(base,alt))
   if mode.startswith('Tsh'):
    assert tok[ok].all()
    t=ts.analyze(T[ok],V[ok],params);r.update(matched_Tsh_only=t[0],paired_vs_Tsh_only=paired(t,alt))
   else:
    assert np.array_equal(base[-1],alt[-1])
  result[mode]=r
  print(mode,'legal',r['legal'],'8D',r['base']['nn']['8']['both'],r['variant']['nn']['8']['both'], '7D',r['base']['nn']['7']['both'],r['variant']['nn']['7']['both'], 'any Vth',r['variant']['common_Vth_input_support_exists'], 'above',r['variant']['common_Vth_support_possible_above_original'],'box',r['variant']['analytic_box_exit_pct_stats']['mean'],flush=True)
 avail=joint_pair_availability(X,V)
 out={'scope':'One fixed logN+.2 and one fixed Tsh−.5/logN+.2 on frozen risk-first16; no current/model/fit or Vth selection. Analytical nominal input support intervals, not actual retune feasibility. Joint observed-pair availability only from geometry, no labels or paired curve estimation.',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
      'original_fingerprints_pass':True,'Tsh_only_prior_fingerprint_pass':True,
      'variants':result,'joint_direction_observed_pair_availability':avail}
 (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print('joint data availability',json.dumps(avail),flush=True)
if __name__=='__main__':main()
