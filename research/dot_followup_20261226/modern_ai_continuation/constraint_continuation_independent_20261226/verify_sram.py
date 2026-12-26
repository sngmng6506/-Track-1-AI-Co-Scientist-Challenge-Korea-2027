"""Independent static SRAM finite-difference/LP and held gate verifier.
No helper/circuit/model invocation; reads private saved receipts; aggregate only.
"""
import collections,csv,hashlib,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.spatial import KDTree
from scipy.stats import qmc
B=Path('track1_private');D=B/'sram_constraint_continuation_20261226'
d=json.loads((D/'PRIVATE_DISCOVERY.json').read_text());s=json.loads((D/'public_summary.json').read_text())
kit=next(Path('track1_in/extracted').iterdir());sp=json.loads((kit/'data/spec.json').read_text())
keys=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0'];rs=sp['reference_sram'];cpp=sp['irds']['CPP_nm'];space=sp['fixed']['sram_spacing_nm'];loW,hiW=sp['bounds']['W']
# Independent exact candidate export, not archived discovery values.
anc=pd.read_csv(B/'sram_reserve_export_20261226'/'PRIVATE_H5H_RESERVE_task5_sram_NOT_SUBMISSION.csv',float_precision='round_trip')[keys+['W_PU','W_PD','W_PG']].to_numpy()
old=json.loads((B/'sram_trust_pareto_20261226'/'PRIVATE_DISCOVERY.json').read_text())['rows']['anchors']
bounds=np.array([sp['bounds'][k] for k in keys]+[sp['bounds']['W']]*3);dr=np.r_[.03*(bounds[:7,1]-bounds[:7,0]),[.5]*3];wSum=rs['W_PU']+max(rs['W_PD'],rs['W_PG'])+1.5*space
thr=np.array([0.,0.,30.]);strict=np.array([8.,8.,31.]);scale=np.array([5.,20.,20.,10.])
T0=np.tile(thr,4);counts=0;roles=0
def ck(b):
 global counts
 assert bool(b);counts+=1
def cl(x,y,atol=1e-11):
 ck(np.allclose(x,y,atol=atol,rtol=0))
def logtr(X):
 x=np.array(X,float,copy=True);x[..., [0,1,2,3,4,7]]=np.log(x[..., [0,1,2,3,4,7]])
 return x
par={}
for p in 'np':
 x=logtr(pd.read_csv(kit/'data'/f'device_train_{p}.csv',usecols=keys+['W'])[keys+['W']].to_numpy())
 m=x.mean(0);sd=x.std(0);z=(x-m)/sd;tree=KDTree(z);par[p]=m,sd,tree,np.quantile(tree.query(z,k=2)[0][:,1],.9)
def area(x):return 100*(1-(x[7]+max(x[8:])+1.5*space)/wSum)
def decode(i,u):
 if (np.abs(u)>1).any():return None
 x=anc[i]+(2*((u+1)/2)-1)*dr
 if not ((x>=bounds[:,0])&(x<=bounds[:,1])).all() or cpp-x[0]-2*x[3]-2<sp['process_rules']['min_contact_length_nm']:return None
 a=area(x)
 if not -1e-12<=a<=5+1e-12:return None
 ratios=[]
 for j,p in ((7,'p'),(8,'n'),(9,'n')):
  m,sd,tr,q90=par[p];ratios.append(float(tr.query((logtr(np.r_[x[:7],x[j]])-m)/sd)[0]/q90))
 if max(ratios)>1+1e-12:return None
 return x,a,max(ratios)
rows=d['rows'];A=rows['anchors'];L=rows['linear'];C=rows['baseline']
ck(anc.shape==(5,10) and np.array_equal(anc,[r['x'] for r in A]) and np.array_equal(anc,[r['x'] for r in old]))
ck(L[:5]==C[:5]==A)
# Cache binding and exact job keys/risk values, no private coordinates emitted.
def serial(z):return json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)
def hs(z):return hashlib.sha256(serial(z).encode()).hexdigest()
tapes={};unique=set()
for row in A+C[5:]+L[5:]:
 global_dummy=None
 q=np.asarray(row['q']);i=min(int(q[0]*5),4);x,a,n=decode(i,2*q[1:]-1);cl(x,row['x'],1e-13);cl(a,row['area']);cl(n,row['nn_max']);roles+=3
 ck(tuple(row['x']) not in unique);unique.add(tuple(row['x']))
 vals=np.array(row['mode_seed_metrics']);ck(vals.shape==(2,2,3))
 for j,m in enumerate(('full_geometry_residual','upper_marginal_nested_bc_p95_scenario')):
  for k,seed in enumerate((2026122609130,2026122609131)):
   job=[row['x'],m,seed,2000];p=json.loads((D/'PRIVATE_CALLS'/f'{hs(job)}.json').read_text())
   ck(p['job']==job and p['result']==row['records'][2*j+k] and p['result']['valid'])
   ck(p['result']['metric']==vals[j,k].tolist())
   h=p['result']['tape']
   if seed not in tapes:tapes[seed]=h
   ck(tapes[seed]==h)
 worst=vals.min((0,1));r=(worst>=thr).all();o=np.r_[a,worst-thr]/scale
 cl(worst,row['worst_metrics']);cl(o,row['objective']);cl(np.maximum(-o[1:],0).sum(),row['violation']);ck(r==row['raw'])
ck(len(unique)==31 and len(list((D/'PRIVATE_CALLS').glob('*.json')))==124 and len(set(tapes.values()))==2)
prior={q['tape'] for r in old for q in r['records']}
ck(not prior&set(tapes.values()))
i=min([j for j,r in enumerate(A) if r['raw']],key=lambda j:(-A[j]['area'],-min(A[j]['worst_metrics'][:2]),j));ck(i==d['anchor_index'])
x=anc[i];y=np.asarray(A[i]['mode_seed_metrics']).ravel()
# Reconstruct actual fixed one-sided probe directions and gradients.
fd=L[5:15];J=np.empty((12,10))
for j,r in enumerate(fd):
 for h in (.5,-.5):
  u=np.zeros(10);u[j]=h;rd=decode(i,u)
  if rd is not None:
   cl(rd[0],r['x'],1e-13);J[:,j]=(np.asarray(r['mode_seed_metrics']).ravel()-y)/h;break
 else:raise AssertionError('no legal stencil')
cl(J,d['jacobian'])
# Reconstruct baseline PG width and local Sobol choices, all deterministic and input-only.
seen={tuple(r['x']) for r in A};bx=[]
for h in (.1,.2,.3,.4,.5):
 for j in range(5):
  u=np.zeros(10);u[-1]=-h/dr[-1];z=decode(j,u)
  if z is not None and tuple(z[0]) not in seen:
   bx.append(z[0]);seen.add(tuple(z[0]))
   if len(bx)==7:break
 if len(bx)==7:break
for q in qmc.Sobol(10,scramble=True,seed=2026122609132).random_base2(12):
 z=decode(i,2*q-1)
 if z is not None and tuple(z[0]) not in seen:
  bx.append(z[0]);seen.add(tuple(z[0]))
  if len(bx)==13:break
cl(bx,[r['x'] for r in C[5:]],1e-13)
# Independent LP constraint form: epigraph of max(width_PD,width_PG), contact and area interval.
mat=[np.r_[-r,0] for r in J];bb=list(y-T0)
for j in (8,9):
 z=np.zeros(11);z[j]=dr[j];z[-1]=-1;mat.append(z);bb.append(-x[j])
z=np.zeros(11);z[0]=dr[0];z[3]=2*dr[3];mat.append(z);bb.append(cpp-2-sp['process_rules']['min_contact_length_nm']-x[0]-2*x[3])
z=np.zeros(11);z[7]=dr[7];z[-1]=1;mat.extend([z,-z]);bb.extend([wSum-1.5*space-x[7],x[7]-(.95*wSum-1.5*space)])
lim=list(zip(np.maximum(-1,(bounds[:,0]-x)/dr),np.minimum(1,(bounds[:,1]-x)/dr)))+[(loW,hiW)]
ob=np.zeros(11);ob[7]=dr[7];ob[-1]=1
lp=linprog(ob,A_ub=np.array(mat),b_ub=bb,bounds=lim,method='highs')
ck(lp.success);cl(lp.x,d['lp_x']);ck((np.array(mat)@lp.x<=np.array(bb)+1e-9).all())
for frac,row,diag in zip((.5,.75,1.),L[15:],s['lp_prediction_diagnostic']):
 z=decode(i,frac*lp.x[:10]);cl(z[0],row['x'],1e-13)
 pred=y+J@(frac*lp.x[:10]);true=np.asarray(row['mode_seed_metrics']).ravel()
 ck(bool((pred>=T0-1e-10).all())==diag['predicted_all4_raw']);ck(bool((true>=T0).all())==diag['actual_all4_raw']);cl(np.max(abs(pred-true).reshape(4,3),axis=0),diag['max_abs_constraint_difference'])
# Scalar independent identical portfolio-choice priority with fixed anchors order only when explicitly pre-existing.
def choose(rows):
 pool=[i for i,r in enumerate(rows) if r['raw']];out=[]
 if pool:
  j=min(pool,key=lambda j:(-rows[j]['area'],j));out.append(j);pool.remove(j)
 if pool:
  j=min(pool,key=lambda j:(-min(rows[j]['objective'][1:]),-rows[j]['area'],j));out.append(j);pool.remove(j)
 while pool and len(out)<5:
  def mind(j):return min(math.dist(rows[j]['objective'],rows[k]['objective']) for k in out)
  j=min(pool,key=lambda j:(-mind(j),-rows[j]['area'],j));out.append(j);pool.remove(j)
 out+=(sorted((i for i in range(len(rows)) if i not in out),key=lambda j:(rows[j]['violation'],-rows[j]['area'],j))[:5-len(out)])
 return [rows[j] for j in out]
def nondom(a):
 return [r for i,r in enumerate(a) if not any(all(x>=y for x,y in zip(q,r)) and any(x>y for x,y in zip(q,r)) for j,q in enumerate(a) if i!=j)]
def hv(a): # exact recursive union of zero-anchored positive boxes
 a=[r for r in a if min(r)>0];a=nondom(a)
 if not a:return 0.
 if len(a[0])==1:return max(r[0] for r in a)
 xs=sorted(set(r[0] for r in a));last=0.;total=0.
 for x in xs:
  total+=(x-last)*hv([r[1:] for r in a if r[0]>=x]);last=x
 return total
stats={}
for k,rs in rows.items():
 raw=[r for r in rs if r['raw']];p=s['population'][k]
 ck(p['evaluated']==len(rs) and p['valid']==len(rs) and p['raw_feasible']==len(raw));cl(p['best_area_pct'],max([r['area'] for r in raw]+[0]));cl(p['hv'],hv([r['objective'] for r in raw]));ck(p['pareto_raw_count']==len(nondom([r['objective'] for r in raw])))
 chosen=choose(rs);ck([r['x'] for r in chosen]==d['selected'][k])
 z=np.array([r['mode_seed_metrics'] for r in chosen]);a=np.array([r['area'] for r in chosen])
 rr=(z>=thr).all(3);joint=rr.all(1);fixed=joint.all(1);sm=(z>=strict).all(3);floor=np.min(z[:,:,:,:2],axis=(1,2,3))
 st=dict(raw_joint_by_tape=joint.sum(0).tolist(),coverage=int(joint.any(0).sum()),fixed_raw_all_preferred=int(fixed.sum()),best_fixed_area_pct=float(np.where(fixed,a,0).max()),best_area_by_tape_pct=np.where(joint,a[:,None],0).max(0).tolist(),worst_best_area_pct=float(np.where(joint,a[:,None],0).max(0).min()),comparable_min_margin_max_mV=float(floor[fixed].max()) if any(fixed) else None,comparable_rows=int(sum(fixed)),preferred_strict_with_area=int((sm.all((1,2))&(a>=2.5-1e-12)).sum()),all_mode_strict_count=int(sm.all((1,2)).sum()),all_mode_raw_count=int(rr.all((1,2)).sum()),old_guard_count=None)
 for key,v in st.items():
  if v is None:ck(s['discovery']['policies'][k][key] is None)
  else:cl(v,s['discovery']['policies'][k][key])
 stats[k]=st
a=stats['linear'];refs=[stats['anchors'],stats['baseline']]
g=dict(coverage_nonregress=a['coverage']>=max(r['coverage'] for r in refs),area_gain_pass=a['best_fixed_area_pct']>=max(r['best_fixed_area_pct'] for r in refs)+.25-1e-12)
for k,v in g.items():ck(s['discovery'][k]==v)
ck(not s['discovery']['gate'] and not g['area_gain_pass'] and s['gate']=='HOLD_DEVELOPMENT_STOP' and s['held'] is None)
ck(s['actual_dev_calls']==124 and s['dev_draw_memberships']==248000)
out={'scope':'independent receipt/geometry/KDTree/LP/proposal/selector/static arithmetic; no new simulator or model calls','checks':counts,'unique_designs_verified':31,'role_support_checks':roles,'atomic_helper_receipts':124,'distinct_paired_tapes':2,'had_held':False,'actual_all4_raw_lp_fractions':[z['actual_all4_raw'] for z in s['lp_prediction_diagnostic']],'best_fixed_area_percent':[stats[k]['best_fixed_area_pct'] for k in ('anchors','baseline','linear')],'raw_feasible_population':[s['population'][k]['raw_feasible'] for k in ('anchors','baseline','linear')],'development_gate':s['discovery']['gate'],'adopted':False,'full_old_guard_known':False}
print(json.dumps(out,indent=2))
