"""Same frozen candidates after development gate; provided model-only held comparison."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,time,hashlib,json
from pathlib import Path
import numpy as np
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(P/q) for q in ('delivery','latent_kernel','task1_vt_offset','practical','logic_risk_engine','logic_supported_search','logic_fixed_shortlist_mc')]
import offset_checkpoint_export as O,hybrid_checkpoint_export as H
import search as S,engine as E,fixed_mc as F
from mbcfet_kit import compact as c
KEYS=S.KEYS; CAPS=np.array([3,3*.87*.92,3/1.35])*1e-9; Q=(20261226092407,20261226092408);MC=(20261226092403,20261226092404,20261226092405,20261226092406)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(p,z):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:json.dump(z,f,allow_nan=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def main():
 t=time.monotonic()
 dec=json.loads((HERE/'PRIVATE_DECISION.json').read_text());assert dec['gate']
 ck=P/'task1_vt_offset/checkpoint_private'; hk=P/'latent_kernel/checkpoint_private'
 assert sha(ck/O.BASE_NAME)==sha(hk/H.BASE_NAME)
 files=[HERE/'PRIVATE_DECISION.json',HERE/'audit.py',HERE/'LOCK.md',HERE/'HELD_LOCK.md',HERE/'held.py',ck/O.BASE_NAME,ck/O.OFFSET_NAME,hk/H.BASE_NAME,hk/H.KERNEL_NAME]
 binding={str(i):sha(f) for i,f in enumerate(files)}
 model,_,_=O.load(ck);hy,_,_=H.load(hk)
 names=['anchor','sobol','adaptive']
 z=np.array([dec['selected'][k]['z'] for k in names])
 X=z[:,:8];V=z[:,8]
 rr={**c.SPEC['reference_device'],**c.SPEC['reference_logic']};rf=np.array([[rr[k] for k in KEYS]+[rr['Vth0']]])
 def legal(y):
  x=y[:-1];v=y[-1];g=dict(zip(KEYS,x));g['Vth0']=v;wn=g.pop('Wn');wp=g.pop('Wp')
  assert all(c.BOUNDS[k][0]<=float(w)<=c.BOUNDS[k][1] for k,w in g.items()) and c.process_ok(g) and all(c.BOUNDS['W'][0]<=w<=c.BOUNDS['W'][1] for w in (wn,wp))
  return g,float(wn),float(wp)
 designs=[legal(y) for y in np.vstack([z,rf])]
 receipt=HERE/'PRIVATE_HELD_RECEIPTS';receipt.mkdir(exist_ok=True)
 bp=receipt/'binding.json'
 if bp.exists(): assert json.loads(bp.read_text())==binding
 else:writej(bp,binding)
 models=[model,hy]; qm=[];ds=[];mc=[]
 for i,m in enumerate(models):
  ns=S.lock_ns(m);assert np.all(ns['support'](X)<=.75+1e-12)
  ds.append(ns['delay'](X,V))
  qs=[]
  for q,seed in enumerate(Q):
   out=E.risks_multi(m,X,V,S.nodes(12,seed),CAPS,chunk=1,fast=True).T
   assert out.shape==(3,3) and np.isfinite(out).all()
   qs.append(out.tolist())
  qm.append(qs)
  rows=[]
  for j,seed in enumerate(MC):
   rs=[]
   for k,d in enumerate(designs):
    path=receipt/f'{i}_{j}_{k}.json'
    if path.exists():v=json.loads(path.read_text())
    else:v=F.run(m,*d,seed);writej(path,v)
    rs.append(v)
   rows.append(rs)
   print('MC_COMPLETE_MODEL_SEED',i,j,flush=True)
  mc.append(rows)
 qm=np.array(qm);ds=np.array(ds); tps=np.array([[[a['p99_fo3_ps'] for a in b] for b in r] for r in mc])
 leak=np.array([[[a['p99_leak_nA'] for a in b] for b in r] for r in mc]); stress=np.array([[[a['counts'][0] for a in b] for b in r] for r in mc])
 tapes=np.array([[[a['tape_sha256'] for a in b] for b in r] for r in mc]);assert (tapes==tapes[0,:,0][None,:,None]).all() and len(set(tapes[0,:,0]))==4
 gain=100*(1-tps[:,:,:3]/tps[:,:,3,None])
 raw=leak[:,:,:3]<=3;f2=leak[:,:,:3]<=CAPS[1]*1e9;qraw=(qm[:,:,:,0]<=.01);qf2=(qm[:,:,:,1]<=.01)
 strict=(qm[:,:,:,2]<=S.OLD_TARGET).all((0,1))&(ds<=6.6).all(0)
 g=dict(adaptive_raw_f2_all=bool(raw[:,:,2].all() and f2[:,:,2].all()),adaptive_conditional_raw_f2_all=bool(qraw[:,:,2].all() and qf2[:,:,2].all()),
        paired_gain_material_all=bool(((gain[:,:,2,None]-gain[:,:,:2])>=.30).all()),
        empirical_stress_counts_nonregress=bool((stress[:,:,2,None]<=stress[:,:,:2]).all()),
        q_raw_stress_nonregress=bool((qm[:,:,2,None,[0,2]]<=qm[:,:,:2,:][:,:,:,[0,2]]+.00005).all()) if False else bool((qm[:,:,2:3][:,:,:,[0,2]]<=qm[:,:,:2][:,:,:,[0,2]]+.00005).all()),
        old_strict_nonloss=bool(not strict[:2].any() or strict[2]))
 out=dict(scope='furnished helper model-only held conditional optimizer; fixed designs and exact same tape',
  candidate_MC_calls=24,reference_MC_calls=8,modeled_draw_memberships=64000,distinct_same_paired_tapes=4,conditional_candidate_evaluations=12,
  raw_pass_of8=raw.sum((0,1)).tolist(),F2_pass_of8=f2.sum((0,1)).tolist(),QMC_raw_pass_of4=qraw.sum((0,1)).tolist(),QMC_F2_pass_of4=qf2.sum((0,1)).tolist(),
  min_paired_ref_gain_pct=gain.min((0,1)).tolist(),max_paired_ref_gain_pct=gain.max((0,1)).tolist(),min_adaptive_gain_difference_pp=(gain[:,:,2,None]-gain[:,:,:2]).min((0,1)).tolist(),
  conditional_old_strict_pass=strict.tolist(),gates=g,development_gate=True,held_gate=all(g.values()),old_guard_changed=False,adopted=False,seconds=time.monotonic()-t,
  status='PASS_CONDITIONAL_ONLY' if all(g.values()) else 'HOLD_CONFIRMATION_STOP')
 assert all(sha(f)==binding[str(i)] for i,f in enumerate(files))
 writej(HERE/'PRIVATE_HELD.json',dict(mc=mc,qmc=qm.tolist(),delays=ds.tolist()))
 writej(HERE/'held_public_summary.json',out);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
