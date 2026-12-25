"""Fixed input-only Tsh minus .5 nm support, no Vth choice or model evaluation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'sram_supported_pool'))
from pool import KIT,DEV_KEYS,BOUNDS
from mbcfet_kit.compact import process_ok
from mbcfet_kit.variation import G
KEYS=[k for k in DEV_KEYS if k!='Vth0']+['Wn','Wp']
K8=DEV_KEYS+['W'];K7=[k for k in K8 if k!='Vth0']
VI=K8.index('Vth0')
LO,HI=BOUNDS['Vth0']
TOL=1e-12

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(x):
 x=np.asarray(x,float)
 return None if not len(x) else {k:float(v) for k,v in [('min',x.min()),('mean',x.mean()),('median',np.median(x)),('max',x.max())]}
def trans(x,keys):
 y=np.array(x,float,copy=True)
 j=[i for i,k in enumerate(keys) if k not in ('Vth0','logN')]
 assert (y[:,j]>0).all();y[:,j]=np.log(y[:,j])
 return y
def setup():
 params={}
 for p in 'np':
  d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=K8)[K8].to_numpy(float)
  assert d.shape==(1200,8) and np.isfinite(d).all()
  for keyset in (K7,K8):
   f=trans(d[:,[K8.index(k) for k in keyset]],keyset)
   mu=f.mean(0);sd=f.std(0);assert (sd>0).all()
   z=(f-mu)/sd;D=cdist(z,z);np.fill_diagonal(D,np.inf);q=float(np.quantile(D.min(1),.9))
   params[p,len(keyset)]=(mu,sd,z,q,d)
 return params
def design(X,V,p):
 return np.column_stack([V if k=='Vth0' else X[:,KEYS.index('W'+p)] if k=='W' else X[:,KEYS.index(k)] for k in K8])
def measure(X,V,params):
 nn={}
 for keyset in (K7,K8):
  for p in 'np':
   d=design(X,V,p)
   mu,sd,z,q,_=params[p,len(keyset)]
   f=(trans(d[:,[K8.index(k) for k in keyset]],keyset)-mu)/sd
   nn[p,len(keyset)]=cdist(f,z).min(1)/q
 return nn
def support(X):
 p=np.ones(len(X))
 for k in ('Lg','Tsh','Tis'):
  lo,hi=BOUNDS[k];v=X[:,KEYS.index(k)];s=G[k+'_nm'];p*=ndtr((hi-v)/s)-ndtr((lo-v)/s)
 lo,hi=BOUNDS['W'];u=X[:,KEYS.index('Wn')];v=X[:,KEYS.index('Wp')];s=G['W_nm']
 p*=ndtr((hi-np.maximum(u,v))/s)-ndtr((lo-np.minimum(u,v))/s)
 return 1-p
def merged(intervals):
 out=[]
 for lo,hi in sorted(intervals):
  if not out or lo>out[-1][1]:out.append([float(lo),float(hi)])
  elif hi>out[-1][1]:out[-1][1]=float(hi)
 return out
def common_interval_geometry(X,V,params):
 sets={}
 for p in 'np':
  d=design(X,V,p)
  mu,sd,z,q,raw=params[p,8]
  f=(trans(d,K8)-mu)/sd
  other=[j for j in range(8) if j!=VI]
  square=cdist(f[:,other],z[:,other],'sqeuclidean')
  sols=[]
  q*=1+TOL
  for ss in square:
   good=ss<=q*q
   r=sd[VI]*np.sqrt(np.maximum(q*q-ss[good],0))
   a=np.maximum(LO,raw[good,VI]-r);b=np.minimum(HI,raw[good,VI]+r)
   sols.append(merged([(l,h) for l,h in zip(a,b) if l<=h]))
  sets[p]=sols
 out=[]
 for a,b in zip(sets['n'],sets['p']):
  out.append(merged([(max(l,L),min(h,H)) for l,h in a for L,H in b if max(l,L)<=min(h,H)]))
 return out

def analyze(X,V,params):
 nn=measure(X,V,params);sup=support(X)
 n=len(X);in8=(nn['n',8]<=1+TOL)&(nn['p',8]<=1+TOL);in7=(nn['n',7]<=1+TOL)&(nn['p',7]<=1+TOL)
 intervals=common_interval_geometry(X,V,params)
 actual=np.array([any(lo-TOL<=v<=hi+TOL for lo,hi in s) for v,s in zip(V,intervals)])
 assert np.array_equal(in8,actual)
 any_interval=np.array([bool(v) for v in intervals])
 lengths=np.array([sum(hi-lo for lo,hi in r) for r in intervals])
 below=np.array([any(lo<v-TOL for lo,hi in s) for v,s in zip(V,intervals)])
 above=np.array([any(hi>v+TOL for lo,hi in s) for v,s in zip(V,intervals)])
 lo={str(d):{'both':int(g.sum()),'n':int((nn['n',d]<=1+TOL).sum()),'p':int((nn['p',d]<=1+TOL).sum()),'max_both_role_ratio_stats':stats(np.maximum(nn['n',d],nn['p',d]))}
     for d,g in [(7,in7),(8,in8)]}
 summary={'points':n,'nn':lo,'analytic_box_exit_pct_stats':stats(100*sup),
          'support_A_B_counts':{'A':int((sup<=.75).sum()),'B':int((sup<=.35).sum())},
          'common_Vth_input_support_exists':int(any_interval.sum()),
          'common_Vth_interval_total_length_mV_stats_all':stats(1e3*lengths),
          'common_Vth_interval_total_length_mV_stats_nonempty':stats(1e3*lengths[any_interval]),
          'common_Vth_support_possible_below_original':int(below.sum()),
          'common_Vth_support_possible_above_original':int(above.sum()),
          'common_Vth_support_possible_but_frozen_not_supported':int((any_interval&~in8).sum()),
          'joint_7D_and_common_Vth_input_support':int((in7&any_interval).sum())}
 return summary,in7,in8,any_interval,sup

def main():
 for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
  dg,p=line.split(maxsplit=1);assert sha(HERE/p)==dg
 z=np.load(ROOT/'logic_supported_search/private_shortlist.npz',allow_pickle=False)
 X=z['x'];V=z['Vth0'];assert X.shape==(16,8) and tuple(z['keys'])==tuple(KEYS)
 box=np.array([BOUNDS.get(k,BOUNDS['W']) for k in KEYS])
 assert ((X>=box[:,0])&(X<=box[:,1])).all() and process_ok({k:X[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')}).all()
 params=setup();base,nb7,nb8,wb,sb=analyze(X,V,params)
 assert base['nn']['7']['both']==16 and base['nn']['8']['both']==14
 assert base['support_A_B_counts']=={'A':16,'B':12}
 Y=X.copy();Y[:,KEYS.index('Tsh')]-=.5
 b=((Y>=box[:,0])&(Y<=box[:,1])).all(1);p=process_ok({k:Y[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')});ok=b&p
 assert np.array_equal(Y[:,[KEYS.index('Wn'),KEYS.index('Wp')]],X[:,[KEYS.index('Wn'),KEYS.index('Wp')]])
 out={'scope':'Geometry-only fixed Tsh−.5 nm on immutable risk-first16; no Vth chosen; analytically available both-polarity 8D NN input interval not actual retuned feasibility, not safety/performance. Prior H4a no local pairs remains unchanged.',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
      'total':16,'legal':int(ok.sum()),'nominal_bounds_pass':int(b.sum()),'nominal_process_pass':int(p.sum()),'baseline_all':base}
 if ok.any():
  matched,b7,b8,bw,bs=analyze(X[ok],V[ok],params)
  variant,v7,v8,vw,vs=analyze(Y[ok],V[ok],params)
  paired={}
  for name,a,c in [('7D',b7,v7),('8D_original_Vth',b8,v8),('8D_any_common_Vth',bw,vw),('classA',bs<=.75,vs<=.75),('classB',bs<=.35,vs<=.35)]:
   paired[name]={'both_pass':int((a&c).sum()),'old_pass_new_fail':int((a&~c).sum()),'old_fail_new_pass':int((~a&c).sum()),'both_fail':int((~a&~c).sum())}
  out.update(baseline_matched_legal=matched,variant_legal=variant,paired_support=paired,paired_box_exit_delta_pp_stats=stats(100*(vs-bs)))
 (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
