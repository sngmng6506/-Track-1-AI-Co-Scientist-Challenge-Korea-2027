"""Frozen model conditional-tail implicit gradient vs equal-budget local Sobol.
Only supplied helper model diagnostics; no new training or official score.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from scipy.optimize import brentq,linprog
P=Path('track1_private').resolve(); HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(P/q) for q in ('delivery','latent_kernel','task1_vt_offset','practical','logic_risk_engine','logic_supported_search','logic_fixed_shortlist_mc')]
import offset_checkpoint_export as O
import hybrid_checkpoint_export as H
import search as S,engine as E
from mbcfet_kit import compact as c
KEYS=S.KEYS; B=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k] for k in KEYS]); R=B[:,1]-B[:,0];L=B[:,0]
VB=c.BOUNDS['Vth0']; TARGET=.008; CAP=np.array([3,3*.87*.92,3/1.35])*1e-9
BUDGET=32; RAD=.04; STEP=.005; VSTEP=.001; SEED=20261226092401; SOB=20261226092402
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(path,row):
 t=path.with_suffix('.tmp')
 with t.open('w') as f:
  json.dump(row,f,allow_nan=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
 os.replace(t,path)
class Budget(Exception):pass
class Invalid(Exception):pass
def main():
 t=time.monotonic()
 p=P/'logic_raw_portfolio_20261226/PRIVATE_FROZEN_PORTFOLIO.npz';ck=P/'task1_vt_offset/checkpoint_private'
 files=[p,ck/O.BASE_NAME,ck/O.OFFSET_NAME,HERE/'LOCK.md',HERE/'audit.py',P/'logic_risk_engine/engine.py']
 binding={str(i):sha(f) for i,f in enumerate(files)}
 model,_,_=O.load(ck);ns=S.lock_ns(model);Z=S.nodes(10,SEED)
 with np.load(p,allow_pickle=False) as d:
  assert list(d['keys'])==KEYS
  i=list(d['slots']).index('fast_24_all')
  x0=d['x'][i].copy();vold=float(d['Vth0'][i]);slim=float(d['support_caps'][i]);dlim=float(d['speed_caps'][i]);cl=str(d['classes'][i])
 assert cl=='A' and slim==.75 and dlim==6.6
 rr={**c.SPEC['reference_device'],**c.SPEC['reference_logic']}
 ref=float(ns['delay'](np.array([[rr[k] for k in KEYS]]),np.array([rr['Vth0']]))[0])
 def support(x):return float(ns['support'](x[None,:])[0])
 def legal(x):
  return bool(np.isfinite(x).all() and ((x>=B[:,0])&(x<=B[:,1])).all() and
     c.process_ok(dict(zip(KEYS,x))) and support(x)<=slim+1e-12)
 assert legal(x0) and VB[0]<=vold<=VB[1]
 receipt=HERE/'PRIVATE_RECEIPTS'
 receipt.mkdir(exist_ok=True)
 bpath=receipt/'binding.json'
 if bpath.exists():assert json.loads(bpath.read_text())==binding
 else:writej(bpath,binding)
 recs={}
 class Bank:
  def __init__(self,name,common=None):
   self.name=name;self.rows=[] if common is None else list(common.rows);self.shared=len(self.rows)
  def ev(self,x,v):
   assert legal(x) and VB[0]<=v<=VB[1]
   z=np.r_[x,v].tolist();key=hashlib.sha256(np.r_[x,v].astype('<f8').tobytes()).hexdigest()
   for r in self.rows:
    if r['key']==key:
     if not r['valid']:raise Invalid('invalid_cached')
     return r
   if len(self.rows)>=BUDGET:raise Budget('risk_budget')
   path=receipt/(self.name+'_'+key+'.json')
   if path.exists():
    r=json.loads(path.read_text());assert r['key']==key and r['z']==z
   else:
    try:
     risks=E.risks_multi(model,x[None,:],np.array([v]),Z,CAP,chunk=1,fast=True)[:,0]
     D=float(ns['delay'](x[None,:],np.array([v]))[0]);sup=support(x)
     assert np.isfinite(risks).all() and (risks>=0).all() and (risks<=1).all() and np.isfinite(D) and D>0
     r=dict(key=key,z=z,valid=True,r=risks.tolist(),delay=D,support=sup,v=float(v))
    except (ValueError,AssertionError,FloatingPointError,OverflowError):
     r=dict(key=key,z=z,valid=False,v=float(v))
    writej(path,r)
   self.rows.append(r)
   if not r['valid']:raise Invalid('model_invalid')
   return r
 def root(bank,x,vpred):
  local={}
  def ev(v):
   v=float(v);r=bank.ev(x,v);local[v]=r;return r
  try:
   bracket=None
   for width in (.004,.02,1.):
    lo=max(VB[0],vpred-width);hi=min(VB[1],vpred+width)
    l=ev(lo);h=ev(hi)
    if l['r'][1]<=TARGET and lo==VB[0]:
     return dict(status='lower_endpoint',row=l,root_samples=len(local))
    if l['r'][1]>TARGET and h['r'][1]<=TARGET:
     bracket=(lo,hi);break
   if bracket is None:return dict(status='unbracketed',root_samples=len(local))
   v=float(brentq(lambda w:ev(w)['r'][1]-TARGET,*bracket,xtol=2e-6,maxiter=12))
   ev(max(VB[0],v-.00001));ev(min(VB[1],v+.00001))
   rs=[local[k] for k in sorted(local)]
   above=[r for r in rs if r['r'][1]<=TARGET];below=[r for r in rs if r['r'][1]>TARGET]
   if not (above and below):return dict(status='root_no_bracket',root_samples=len(local))
   a=min(above,key=lambda r:r['v']);b=max(below,key=lambda r:r['v'])
   if not S.lock_ns(model)['monotonic'](np.array([[r['r'][1] for r in rs]]))[0] or not ns['monotonic'](np.array([[r['delay'] for r in rs]]),False)[0]:
    return dict(status='nonmonotone',root_samples=len(local))
   if not (0<a['v']-b['v']<=.00005 and 0<=TARGET-a['r'][1]<=.00005):
    return dict(status='root_residual_or_width',root_samples=len(local))
   return dict(status='verified',row=a,width=a['v']-b['v'],gap=TARGET-a['r'][1],root_samples=len(local))
  except Budget:return dict(status='budget',root_samples=len(local))
  except (Invalid,ValueError,RuntimeError):return dict(status='invalid_or_brent',root_samples=len(local))
 common=Bank('common'); ar=root(common,x0,vold)
 if ar['status']!='verified':
  writej(HERE/'public_summary.json',dict(scope='model-only boundary root',anchor_status=ar['status'],common_risk_calls=len(common.rows),gate=False,adopted=False)); return
 anchor=ar['row'];v0=anchor['v'];rv=np.array(anchor['r']);F=np.r_[rv,anchor['delay'],anchor['support']]
 print('COMMON_ROOT_VERIFIED',len(common.rows),flush=True)
 def vals(r):return np.r_[r['r'],r['delay'],r['support']]
 def eligible(r):
  return r['r'][1]<=TARGET and r['r'][0]<=TARGET and r['r'][0]<=rv[0]+.00005 and r['r'][2]<=rv[2]+.00005 and r['support']<=slim+1e-12
 def strict(r):return r['r'][2]<=S.OLD_TARGET and r['delay']<=dlim and r['support']<=slim
 def gain(r):return 100*(1-r['delay']/ref)
 def record(roots,rt):
  roots.append(rt)
  if 'row' in rt:rt['eligible']=eligible(rt['row'])
 def best(roots):
  return min([anchor]+[r['row'] for r in roots if r.get('eligible')],key=lambda r:r['delay'])
 A=Bank('adaptive',common);BS=Bank('sobol',common)
 ad=[];bs=[];state='NO_DIRECTION';grad_count=0;pred_improve=None;dim=0;directional_agreement=None
 try:
  grads=np.zeros((5,8));limits=[]
  for j in range(8):
   for sig in (1.,-1.):
    x=x0.copy();x[j]+=sig*STEP*R[j]
    if legal(x):
     r=A.ev(x,v0);grads[:,j]=(vals(r)-F)/(sig*STEP)
     limits.append((max(-RAD,(B[j,0]-x0[j])/R[j]),min(RAD,(B[j,1]-x0[j])/R[j])))
     grad_count+=1;break
   else:limits.append((0.,0.))
  dim=len([1 for a,b in limits if b>a])
  dv=VSTEP if v0+VSTEP<=VB[1] else -VSTEP
  r=A.ev(x0,v0+dv);vg=(vals(r)-F)/dv
  if vg[1]>=-.001:state='PLATEAU_OR_NONDECREASING'
  else:
   iv=-grads[1]/vg[1]
   g=grads+vg[:,None]*iv[None,:]
   a=np.zeros(8);a[KEYS.index('Lg')]=R[KEYS.index('Lg')];a[KEYS.index('Tsp')]=2*R[KEYS.index('Tsp')]
   rhs=float(c.contact_len(x0[KEYS.index('Lg')],x0[KEYS.index('Tsp')])-c.SPEC['process_rules']['min_contact_length_nm'])
   mat=np.array([a,iv,-iv,g[4],g[0]/.001,g[2]/.001]);bb=np.array([rhs,VB[1]-v0,v0-VB[0],slim-anchor['support'],0.,0.])
   fit=linprog(g[3],A_ub=mat,b_ub=bb,bounds=limits,method='highs')
   if fit.success and np.linalg.norm(fit.x)>1e-10 and g[3]@fit.x< -1e-9:
    state='LP_DESCENT';pred_improve=float(-100*(g[3]@fit.x)/ref)
    for f in (1.,.5,.25):
     x=x0+f*R*fit.x;vp=v0+f*(iv@fit.x)
     if not legal(x) or not (VB[0]<=vp<=VB[1]):ad.append(dict(status='input_prefilter'));continue
     rt=root(A,x,float(vp));record(ad,rt)
     if rt['status']=='budget':break
   else:state='LP_NO_DESCENT'
 except (Budget,Invalid,ValueError):state='DERIVATIVE_FAIL'
 # Baseline prelocked input order. No objective-based input choice or re-root.
 prop=0;legal_prop=0
 for u in qmc.Sobol(8,scramble=True,seed=SOB).random_base2(8):
  if len(BS.rows)>=BUDGET:break
  prop+=1;x=x0+(2*u-1)*RAD*R
  if not legal(x):continue
  legal_prop+=1
  rt=root(BS,x,v0);record(bs,rt)
  if rt['status']=='budget':break
 a=best(ad);b=best(bs)
 def summarize(bank,roots,w):
  return dict(charged_risk_calls=len(bank.rows),last_partial_root=bool(roots and roots[-1]['status']=='budget'),root_attempts=len(roots),
    root_verified=sum(r['status']=='verified' for r in roots),root_lower_endpoint=sum(r['status']=='lower_endpoint' for r in roots),
    eligible_nonanchor=sum(r.get('eligible',False) for r in roots),root_status_counts={s:sum(r['status']==s for r in roots) for s in sorted({r['status'] for r in roots})},
    best_gain_pct=gain(w),best_delay_proxy_ps=w['delay'],best_old_strict=bool(strict(w)),strict_count_incl_anchor=int(strict(anchor))+sum(strict(r['row']) for r in roots if r.get('eligible')),
    best_same_as_anchor=w['key']==anchor['key'])
 sa=summarize(A,ad,a);sb=summarize(BS,bs,b)
 # Gate uses score-relative gain, same raw and old stress conditions, old strict unchanged.
 gates=dict(material_vs_anchor=gain(a)>=gain(anchor)+.30,material_vs_baseline=gain(a)>=gain(b)+.30,
  raw_nonregress=a['r'][0]<=b['r'][0]+.00005,stress_nonregress=a['r'][2]<=b['r'][2]+.00005,
  old_strict_nonloss=(not(strict(anchor) or strict(b))) or strict(a),eligible=eligible(a))
 gate=all(gates.values())
 assert len(A.rows)<=BUDGET and len(BS.rows)<=BUDGET and all(sha(f)==binding[str(i)] for i,f in enumerate(files))
 writej(HERE/'PRIVATE_DECISION.json',dict(common=common.rows,adaptive=A.rows,sobol=BS.rows,ad_roots=ad,sob_roots=bs,selected=dict(anchor=anchor,adaptive=a,sobol=b),gate=gate))
 out=dict(scope='frozen-model conditional tail equality local implicit-gradient vs bounded Sobol, model-only FD delay proxy',
  charged_budget_each=BUDGET,common_charged_risk_calls=len(common.rows),actual_risk_calls=len(A.rows)+len(BS.rows)-len(common.rows),
  root_qmc_nodes=len(Z),anchor_root_bracket_width_V=ar['width'],anchor_residual_probability=ar['gap'],anchor_gain_pct=gain(anchor),
  anchor_old_strict=bool(strict(anchor)),anchor_delay_proxy_ps=anchor['delay'],adaptive_state=state,shape_derivative_count=grad_count,dimensions_movable=dim,
  lp_predicted_gain_pp=pred_improve,sobol_proposed=prop,sobol_legal_input=legal_prop,adaptive=sa,sobol=sb,development_gates=gates,
  development_gate=gate,held=None,old_guard_changed=False,adopted=False,seconds=time.monotonic()-t,
  status='DEVELOPMENT_GATE_PASS_FREEZE_HOLDOUT_NEXT' if gate else 'HOLD_DEVELOPMENT_STOP')
 writej(HERE/'public_summary.json',out);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
