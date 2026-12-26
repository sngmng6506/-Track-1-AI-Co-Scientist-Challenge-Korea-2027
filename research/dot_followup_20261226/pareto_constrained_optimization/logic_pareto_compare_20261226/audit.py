"""Replay of prelocked model-free Pareto search vs matched Sobol.
No new holdout if archived gate failed. Output aggregate unless PRIVATE flag.
Requires previously authorized private checkpoint and input archive.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.stats import qmc
P=Path('track1_private').resolve();sys.path[:0]=[str(P/q)for q in ('delivery','latent_kernel','task1_vt_offset','practical','logic_risk_engine','logic_supported_search','logic_fixed_shortlist_mc','logic_raw_portfolio_20261226')]
import hybrid_checkpoint_export as H,offset_checkpoint_export as O,search as S,engine as E
from mbcfet_kit import compact as c
SB=2026122690;ES=2026122691;QS=2026122692;F1=1.13*1.08;F2=1/(.87*.92);C=np.array([3,3/F1,3/F2,3/1.35])*1e-9;RT=.008;ST=S.OLD_TARGET;KEYS=S.KEYS
B=np.array([c.BOUNDS['W' if k in ('Wn','Wp')else k]for k in KEYS]+[c.BOUNDS['Vth0']]);L=B[:,0];W=B[:,1]-L
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def physical(u):return np.asarray(u)*W+L
def legal(u,n):
 x=physical(u);return ((u>=0)&(u<=1)).all(1)&c.process_ok({k:x[:,j]for j,k in enumerate(KEYS)if k not in ('Wn','Wp')})&(n['support'](x[:,:8])<=.75+1e-12)
def ev(m,n,u,z):
 x=physical(u);assert legal(u,n).all();r=np.full((len(x),len(C)),np.nan);d=S.safe_apply(n['delay'],x[:,:8],x[:,8])
 for j in range(0,len(x),6):
  sl=slice(j,min(j+6,len(x)))
  try:r[sl]=E.risks_multi(m,x[sl,:8],x[sl,8],z,C,chunk=6,fast=True).T
  except (AssertionError,ValueError,FloatingPointError):
   for i in range(sl.start,sl.stop):
    try:r[i]=E.risks_multi(m,x[i:i+1,:8],x[i:i+1,8],z,C,chunk=1,fast=True).T[0]
    except (AssertionError,ValueError,FloatingPointError):pass
 s=n['support'](x[:,:8]);ok=np.isfinite(r).all(1)&np.isfinite(d)&(d>0);return np.c_[d,r,s,ok]
def rank(rec):
 valid=rec[:,6]>0;v=np.maximum(0,np.where(valid,rec[:,1],np.inf)-RT);y=np.c_[rec[:,0],np.log1p(rec[:,4]/ST),rec[:,5]];y[~valid]=np.inf
 eq=v[:,None]==v[None];dom=(v[:,None]<v[None])|(eq&(y[:,None,:]<=y[None,:,:]).all(2)&(y[:,None,:]<y[None,:,:]).any(2));np.fill_diagonal(dom,False)
 rem=np.ones(len(rec),bool);r=np.full(len(rec),-1,int);crowd=np.zeros(len(rec));f=0
 while rem.any():
  ix=np.flatnonzero(rem&~dom[rem,:].any(0));assert len(ix)>0;r[ix]=f
  if len(ix)<=2:crowd[ix]=np.inf
  else:
   for k in range(3):
    a=ix[np.argsort(y[ix,k],kind='stable')];lo=y[a[0],k];hi=y[a[-1],k]
    if np.isfinite(lo)and np.isfinite(hi)and hi>lo:
     crowd[a[[0,-1]]]=np.inf;crowd[a[1:-1]]+=(y[a[2:],k]-y[a[:-2],k])/(hi-lo)
  rem[ix]=False;f+=1
 return r,crowd
def order(rec):
 r,d=rank(rec);return np.lexsort((np.arange(len(rec)),-d,r))
def portfolio(u,rec):
 use=np.flatnonzero((rec[:,6]>0)&(rec[:,1]<=RT));picks=[];roles=[]
 def take(indices,k,role):
  a=[i for i in indices if i not in picks]
  if a:picks.append(int(min(a,key=lambda i:(rec[i,k],i))));roles.append(role)
 take(use,0,'fast_raw');take(use[rec[use,2]<=.01],0,'fast_F1');take(use[rec[use,3]<=.01],0,'fast_F2');take(use,4,'low_stress');take(use,5,'low_support')
 nd,_=rank(rec);un=[int(i)for i in use if i not in picks]
 while len(picks)<5 and un:
  q=min(nd[un]);ss=[i for i in un if nd[i]==q];j=min(ss,key=lambda i:(-np.min(np.linalg.norm(u[picks]-u[i],axis=1)),rec[i,0],i));picks.append(j);roles.append('diverse_front');un.remove(j)
 return np.array(picks,int),roles
def summarize(u,r,ix,roles,ref):
 v=r[:,6]>0;f=v&(r[:,1]<=RT);front=rank(r)[0];best=[]
 for j in (1,2,3):
  ok=r[ix,j]<=(RT if j==1 else .01);best.append(float(np.max(100*(1-r[ix[ok],0]/ref)))if ok.any()else None)
 st=(r[:,4]<=ST)&(r[:,0]<=np.where(r[:,5]<=.35,6.85,6.6))&v
 return dict(charged_calls=len(u),finite=int(v.sum()),dev_raw_feasible=int(f.sum()),dev_feasible_pareto_front=int((f&(front==0)).sum()),old_strict_proxy_count=int(st.sum()),portfolio_n=len(ix),portfolio_roles=roles,portfolio_raw_pass=int((r[ix,1]<=RT).sum()),portfolio_F1_pass=int((r[ix,2]<=.01).sum()),portfolio_F2_pass=int((r[ix,3]<=.01).sum()),best_gains_raw_F1_F2_pct=best,portfolio_pairwise_dist_min=float(min(np.linalg.norm(u[a]-u[b])for a,b in itertools.combinations(ix,2))),selected_from_common=int((ix<32).sum()))
def main():
 t=time.perf_counter();op=P/'task1_vt_offset/checkpoint_private';hp=P/'latent_kernel/checkpoint_private';wp=P/'logic_raw_portfolio_20261226/PRIVATE_FROZEN_PORTFOLIO.npz';files=[op/O.BASE_NAME,op/O.OFFSET_NAME,hp/H.BASE_NAME,hp/H.KERNEL_NAME,wp];before=[sha(p)for p in files];assert sha(op/O.BASE_NAME)==sha(hp/H.BASE_NAME)
 m,_,_=O.load(op);n=S.lock_ns(m)
 with np.load(wp,allow_pickle=False)as f:
  assert list(f['keys'])==KEYS and f['x'].shape==(5,8);U=(np.c_[f['x'],f['Vth0']]-L)/W
 assert legal(U,n).all();qs=qmc.Sobol(9,scramble=True,seed=SB).random_base2(12);mask=legal(qs,n);qs=qs[mask];assert len(qs)>=123
 common=np.r_[U,qs[:27]];assert len(np.unique(common,axis=0))==32
 Z=S.nodes(9,QS);rr={**c.SPEC['reference_device'],**c.SPEC['reference_logic']};ref=float(n['delay'](np.array([[rr[k]for k in KEYS]]),np.array([rr['Vth0']]))[0]);r0=ev(m,n,common,Z)
 sob=np.r_[common,qs[27:123]];sr=np.r_[r0,ev(m,n,sob[32:],Z)];eu=common.copy();er=r0.copy();pop=np.arange(32);rng=np.random.default_rng(ES);rejects=generated=0;cursor=27
 for g in range(3):
  ranks,cr=rank(er[pop])
  def tournament():
   ii=rng.integers(0,len(pop),2);return pop[min(ii,key=lambda i:(ranks[i],-cr[i],int(i)))]
  children=[]
  while len(children)<24:
   a,b=eu[tournament()],eu[tournament()];blend=rng.uniform(0,1,9);child=blend*a+(1-blend)*b;mut=rng.random(9)<.25;mut[rng.integers(0,9)]=True;child=np.clip(child+rng.normal(0,.10,9)*mut,0,1);generated+=1
   dup=np.any(np.all(eu==child,axis=1))or any(np.array_equal(child,z)for z in children)
   if dup or not legal(child[None,:],n)[0]:rejects+=1;assert generated<=10000;continue
   children.append(child)
  for j in range(8):children.append(qs[cursor]);cursor+=1
  us=np.array(children);assert legal(us,n).all()and len(np.unique(np.r_[eu,us],axis=0))==len(eu)+32
  er=np.r_[er,ev(m,n,us,Z)];eu=np.r_[eu,us];pool=np.r_[pop,np.arange(len(eu)-32,len(eu))];pop=pool[order(er[pool])[:32]]
 assert len(sob)==len(eu)==128;si,sl=portfolio(sob,sr);ei,el=portfolio(eu,er);s=summarize(sob,sr,si,sl,ref);e=summarize(eu,er,ei,el,ref);bg=s['best_gains_raw_F1_F2_pct'];eg=e['best_gains_raw_F1_F2_pct'];gates=dict(both_five_raw_dev=s['portfolio_n']==e['portfolio_n']==s['portfolio_raw_pass']==e['portfolio_raw_pass']==5,both_F2_dev=bg[2]is not None and eg[2]is not None,F2_gain_improvement_ge_0p3pp=bool(bg[2]is not None and eg[2] is not None and eg[2]-bg[2]>=.30),raw_gain_no_degradation=bool(bg[0]is not None and eg[0]is not None and eg[0]>=bg[0]-1e-10),F1_gain_no_degradation=bool(bg[1]is not None and eg[1]is not None and eg[1]>=bg[1]-1e-10));assert not all(gates.values()),'archived gate mismatch, no holdout';assert before==[sha(p)for p in files]
 overlap=sum(any(np.array_equal(x,y)for y in sob)for x in eu);seloverlap=sum(any(np.array_equal(eu[i],sob[j])for j in si)for i in ei)
 out=dict(scope='provided-model conditional Pareto vs direct Sobol, no actual scorer or safety',common_initial=32,warm_locked_existing=5,common_raw_feasible=int((r0[:,1]<=RT).sum()),raw_screen_target=RT,qmc_screen_nodes=512,logical_charged_calls_each=128,actual_screen_model_candidate_calls=224,unique_input_candidates_total=len(np.unique(np.r_[sob,eu],axis=0)),crossarm_overlap_inputs=int(overlap),selected_overlap=int(seloverlap),input_sobol_prefilter_total=4096,input_sobol_eligible=int(mask.sum()),evo_generated=generated,evo_input_rejects=rejects,development={'sobol':s,'pareto':e},development_gates=gates,development_pass=False,old_strict_rule_changed=False,adopted=False,guard='no actual independent labels',status='HOLD_STOP_DEVELOPMENT',holdout_new_mc_calls=0,repeat_is_deterministic_verification_not_new_evidence=True,seconds=time.perf_counter()-t)
 if '--private-audit' in sys.argv:out['PRIVATE_OBJECTIVE_ROWS']={'sobol':sr.tolist(),'pareto':er.tolist(),'sobol_selected':si.tolist(),'pareto_selected':ei.tolist(),'reference_delay_proxy':ref}
 print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
