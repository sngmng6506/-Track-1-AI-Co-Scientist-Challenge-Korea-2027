"""Static independent logic held 32 receipt and gate recount, no model calls."""
import json,hashlib
from pathlib import Path
import numpy as np
D=Path('track1_private/logic_implicit_boundary_20261226')
p=json.loads((D/'PRIVATE_HELD.json').read_text());s=json.loads((D/'held_public_summary.json').read_text())
counts=0
def ck(b):
 global counts
 assert bool(b);counts+=1
def cl(x,y):
 ck(np.allclose(x,y,atol=1e-12,rtol=1e-12))
mc=p['mc'];dirs=D/'PRIVATE_HELD_RECEIPTS'
for i in range(2):
 for j in range(4):
  for k in range(4):ck(mc[i][j][k]==json.loads((dirs/f'{i}_{j}_{k}.json').read_text()))
ck(len(list(dirs.glob('*.json')))==33)
T=np.array([[[r['p99_fo3_ps'] for r in row] for row in a] for a in mc])
L=np.array([[[r['p99_leak_nA'] for r in row] for row in a] for a in mc])
C=np.array([[[r['counts'][0] for r in row] for row in a] for a in mc])
tapes=np.array([[[r['tape_sha256'] for r in row] for row in a] for a in mc]);ck((tapes==tapes[0,:,0][None,:,None]).all() and len(set(tapes[0,:,0]))==4)
# Compare against the previous two independently archived logic tape banks.
B=Path('track1_private');oldtapes=set()
def collect(obj):
 if isinstance(obj,dict):
  for k,z in obj.items():
   if k in ('tape','tape_sha256') and isinstance(z,str):oldtapes.add(z)
   else:collect(z)
 elif isinstance(obj,list):
  for z in obj:collect(z)
collect(json.loads((B/'logic_raw_portfolio_20261226'/'PRIVATE_MC_METRICS.json').read_text()))
for f in (B/'logic_p99_headroom_ladder_20261226').glob('PRIVATE_ARM_*.json'):
 collect(json.loads(f.read_text()))
ck(len(oldtapes)==8 and not oldtapes&set(tapes[0,:,0]))
q=np.array(p['qmc']);d=np.array(p['delays']);ck(q.shape==(2,2,3,3) and d.shape==(2,3));ck(np.isfinite(T).all() and (T>0).all() and np.isfinite(L).all() and (L>=0).all() and np.isfinite(q).all() and ((q>=0)&(q<=1)).all())
raw=L[:,:,:3]<=3;f2=L[:,:,:3]<=3*.87*.92
qr=q[:,:,:,0]<=.01;qf=q[:,:,:,1]<=.01
g=100*(1-T[:,:,:3]/T[:,:,3,None]);delta=g[:,:,2,None]-g[:,:,:2]
strict=(q[:,:,:,2]<=.001090908).all((0,1))&(d<=6.6).all(0)
gates={'adaptive_raw_f2_all':bool(raw[:,:,2].all() and f2[:,:,2].all()),'adaptive_conditional_raw_f2_all':bool(qr[:,:,2].all() and qf[:,:,2].all()),'paired_gain_material_all':bool((delta>=.30).all()),'empirical_stress_counts_nonregress':bool((C[:,:,2,None]<=C[:,:,:2]).all()),'q_raw_stress_nonregress':bool((q[:,:,2:3][:,:,:,[0,2]]<=q[:,:,:2][:,:,:,[0,2]]+.00005).all()),'old_strict_nonloss':bool(not strict[:2].any() or strict[2])}
for k,v in dict(raw_pass_of8=raw.sum((0,1)),F2_pass_of8=f2.sum((0,1)),QMC_raw_pass_of4=qr.sum((0,1)),QMC_F2_pass_of4=qf.sum((0,1)),min_paired_ref_gain_pct=g.min((0,1)),max_paired_ref_gain_pct=g.max((0,1)),min_adaptive_gain_difference_pp=delta.min((0,1)),conditional_old_strict_pass=strict).items():cl(s[k],v)
ck(s['gates']==gates);ck(s['held_gate']==all(gates.values()));ck(s['candidate_MC_calls']==24 and s['reference_MC_calls']==8 and s['modeled_draw_memberships']==64000 and s['conditional_candidate_evaluations']==12)
o={'scope':'static held receipt and arithmetic check, no simulator; QMC values source-receipt consistency only','checks':counts,'receipt_rows':32,'same_paired_tapes':4,'previous_H4j_H4k_tapes_verified_disjoint':8,'candidate_memberships':24,'reference_memberships':8,'raw_pass_of8':s['raw_pass_of8'],'F2_pass_of8':s['F2_pass_of8'],'min_adaptive_gain_difference_pp':s['min_adaptive_gain_difference_pp'],'gates':gates,'held_gate':s['held_gate'],'adopted':False}
print(json.dumps(o,indent=2))
