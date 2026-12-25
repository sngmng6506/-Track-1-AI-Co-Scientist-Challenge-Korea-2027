"""One frozen priority candidate; geometry/NN support only, exact existing input tapes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import qmc,norm
from scipy.special import ndtr
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'logic_tsh_minus_support'))
import tsh_support as ts
from mbcfet_kit.compact import SPEC,BOUNDS,process_ok,contact_len
from mbcfet_kit.variation import G
FKEYS=ts.KEYS
SEEDS=(271208,271220)
SIG=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
AXES=('Lg','Tsh','W','Tis')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pct(v):return float(100*np.mean(v))
def statistic(x,single_precision=3):
 x=np.asarray(x,float);assert np.isfinite(x).all()
 if len(x)==1:return round(float(x[0]),single_precision)
 return {k:float(v) for k,v in [('min',x.min()),('mean',x.mean()),('median',np.median(x)),('max',x.max())]}
def count(v):return int(np.sum(v))
def role_arrays(X,V,p):return ts.design(X,V,p)
def reference():
 s={**SPEC['reference_device'],**SPEC['reference_logic']}
 return np.array([[s[k] for k in FKEYS]]),np.array([s['Vth0']])
def analytic(X):
 P=[]
 for k,j in zip(AXES,range(4)):
  lo,hi=BOUNDS[k]
  if k=='W':
   low=lo-np.minimum(X[:,FKEYS.index('Wn')],X[:,FKEYS.index('Wp')])
   high=hi-np.maximum(X[:,FKEYS.index('Wn')],X[:,FKEYS.index('Wp')])
  else:
   lo,hi=BOUNDS[k];z=X[:,FKEYS.index(k)];low=lo-z;high=hi-z
  P.append(ndtr(high/SIG[j])-ndtr(low/SIG[j]))
 P=np.stack(P,1)
 ex=1-P;total=1-P.prod(1)
 exc=np.column_stack([ex[:,j]*np.prod(np.delete(P,j,axis=1),axis=1) for j in range(4)])
 l=contact_len(X[:,FKEYS.index('Lg')],X[:,FKEYS.index('Tsp')])
 process=norm.sf((l-SPEC['process_rules']['min_contact_length_nm'])/SIG[0])
 return ex,exc,total,process

def one_role_distance(p,a,params):
 mu,sd,z,q,raw=params[p,8]
 f=(ts.trans(a,ts.K8)-mu)/sd
 d=np.concatenate([cdist(f[i:i+512],z).min(1) for i in range(0,len(f),512)])/q
 return d

def nominal(X,V,params):
 nn=ts.measure(X,V,params);n=len(X);one=n==1
 role={}
 for p in 'np':
  a=role_arrays(X,V,p);mu,sd,z,q,_=params[p,8]
  d=cdist((ts.trans(a,ts.K8)-mu)/sd,z)/q
  assert np.allclose(d.min(1),nn[p,8])
  role[p]={'within_q90_7D':count(nn[p,7]<=1+1e-12),'within_q90_8D':count(nn[p,8]<=1+1e-12),
           'nearest_ratio_7D':statistic(nn[p,7],2),'nearest_ratio_8D':statistic(nn[p,8],2),
           'within_q90_8D_neighbor_counts':statistic((d<=1+1e-12).sum(1),0)}
 return dict(role=role,both_within_q90_7D=count((nn['n',7]<=1+1e-12)&(nn['p',7]<=1+1e-12)),
             both_within_q90_8D=count((nn['n',8]<=1+1e-12)&(nn['p',8]<=1+1e-12)))

def perturbed(X,V,Z,params):
 n=len(X);m=len(Z);arr={};axes={};exit_role={}
 lo,hi=np.array([BOUNDS[k] for k in ts.K8]).T
 for p in 'np':
  a=np.repeat(role_arrays(X,V,p)[:,None,:],m,1)
  for j,k in enumerate(AXES):a[...,ts.K8.index(k)]+=Z[None,:,j]
  bad=(a<lo)|(a>hi)
  exit_role[p]=bad.any(-1)
  axes[p]=np.stack([bad[...,ts.K8.index(k)] for k in AXES],-1)
  arr[p]=one_role_distance(p,a.reshape(n*m,8),params).reshape(n,m)
 box=exit_role['n']|exit_role['p']
 nb=(arr['n']<=1+1e-12)&(arr['p']<=1+1e-12)
 axis=axes['n']|axes['p']
 assert np.array_equal(box,axis.any(-1))
 both_near_inside=nb&~box;both_near_outside=nb&box
 return dict(
  box_exit_pct=statistic(100*box.mean(1),1),
  both_role_near_pct=statistic(100*nb.mean(1),1),
  both_near_and_box_inside_pct=statistic(100*both_near_inside.mean(1),1),
  both_near_and_box_outside_pct=statistic(100*both_near_outside.mean(1),1),
  role_near_pct={p:statistic(100*(arr[p]<=1+1e-12).mean(1),1) for p in 'np'},
  role_median_ratio={p:statistic(np.median(arr[p],axis=1),2) for p in 'np'},
  axis_exit_pct={k:statistic(100*axis[:,:,j].mean(1),0) for j,k in enumerate(AXES)})

def measure(X,V,params):
 n=len(X);box=np.array([BOUNDS.get(k,BOUNDS['W']) for k in FKEYS]);legal=((X>=box[:,0])&(X<=box[:,1])).all(1)&(V>=BOUNDS['Vth0'][0])&(V<=BOUNDS['Vth0'][1])
 process=process_ok({k:X[:,i] for i,k in enumerate(FKEYS) if k not in ('Wn','Wp')})
 if not legal.all() or not process.all():
  return dict(count=n,nominal_box_legal=count(legal),nominal_process_pass=count(process),status='HOLD_ILLEGAL_NO_CLIP')
 a,e,t,p=analytic(X);assert np.allclose(t,ts.support(X),rtol=1e-10,atol=1e-12)
 out={'count':n,'nominal_box_legal':count(legal),'nominal_process_pass':count(process),
      'analytic_box_exit_pct':statistic(100*t,1),
      'analytic_axis_exit_pct':{k:statistic(100*a[:,j],0) for j,k in enumerate(AXES)},
      'analytic_exclusive_axis_exit_pct':{k:statistic(100*e[:,j],0) for j,k in enumerate(AXES)},
      'analytic_contact_rule_exit_pct_separate':statistic(100*p,1),
      'nominal_nn':nominal(X,V,params),
      'dominant_axis':AXES[int(np.argmax(a.mean(0)))],
      'seed':{}}
 for seed in SEEDS:
  Z=norm.ppf(qmc.Sobol(5,scramble=True,seed=seed).random_base2(12))*SIG
  m=perturbed(X,V,Z,params)
  out['seed'][str(seed)]=m
  # The finite QMC tape is not exactly equal to independent Gaussian
  # probabilities, but discrepancy is a numerical sanity check.
  qmean=m['box_exit_pct'] if n==1 else m['box_exit_pct']['mean']
  assert abs(float(100*t.mean())-qmean)<1.5
 return out

def main():
 for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
  dg,p=line.split(maxsplit=1);assert sha(HERE/p)==dg
 target=ROOT/'logic_priority_candidate/private_frozen_candidate.npz'
 z=np.load(target,allow_pickle=False);X=z['x'];V=z['Vth0']
 assert X.shape==(1,8) and V.shape==(1,) and tuple(z['keys'])==tuple(FKEYS)
 prior=np.load(ROOT/'logic_supported_search/private_shortlist.npz',allow_pickle=False);A=prior['x'];B=prior['Vth0'];assert A.shape==(16,8) and tuple(prior['keys'])==tuple(FKEYS)
 R,U=reference();params=ts.setup()
 result={}
 for name,D,F in [('priority_candidate',X,V),('official_reference',R,U),('conservative16',A,B)]:
  result[name]=measure(D,F,params)
  print(name,'support audit complete',flush=True)
 assert result['conservative16']['nominal_nn']['both_within_q90_7D']==16
 assert result['conservative16']['nominal_nn']['both_within_q90_8D']==14
 # Earlier reference_support audit used exact same transformed distance and seed271208.
 prev=json.loads((ROOT/'reference_support/aggregate.json').read_text())
 observed=prev['both']['4096']['standardized_loo_q90_both']/4096*100
 assert abs(result['official_reference']['seed']['271208']['both_role_near_pct']-observed)<=.1
 out={'scope':'Input-only single frozen candidate vs public official reference and prior frozen conservative16. Existing q4096 tapes, nominal geometry + shared global geometric shifts; no model labels, fit, current or risk prediction. Single-point support statistics rounded, no candidate coordinates, nearest rows or per-node arrays. Box and empirical NN diagnostics cannot certify physical risk or official outcomes.',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
      'prior_conservative_reference_parity':True,'result':result}
 (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
