"""Independent read-only arithmetic on archived *summary metrics*, no model/MC."""
from pathlib import Path
from itertools import combinations,product
import math,json,statistics
P=Path('track1_private')
def load(d,n):return json.loads((P/d/n).read_text())
checks=0
def ck(v):
 global checks
 assert v
 checks+=1
def approx(x,y,tol=1e-10):return abs(x-y)<=tol
def cmp_result(x,y):
 if x is None:return y is None
 if isinstance(x,bool):return x==y
 if isinstance(x,(float,int)):return isinstance(y,(float,int)) and approx(x,y)
 if isinstance(x,list):return len(x)==len(y) and all(cmp_result(i,j) for i,j in zip(x,y))
 if isinstance(x,dict):return set(x)<=set(y) and all(cmp_result(z,y[k]) for k,z in x.items())
 return x==y
def mins(rows):return tuple(min(r[i] for r in rows) for i in range(len(rows[0])))
def maxs(rows):return tuple(max(r[i] for r in rows) for i in range(len(rows[0])))
tol=1e-12
def weights(d,total=20): 
 if d==1:
  if total>0:yield (total,)
 else:
  for i in range(1,total-d+2):
   for r in weights(d-1,total-i):yield (i,*r)
def dominates_min(a,b):
 return all(x<=y+tol for x,y in zip(a,b)) and any(x<y-tol for x,y in zip(a,b))
def front_min(rows):return {i for i,b in enumerate(rows) if not any(dominates_min(a,b) for a in rows)}
def best(rows,f):
 z=[f(r) for r in rows];m=min(z)
 return {i for i,v in enumerate(z) if v<=m+tol}
def diag(rows,groups):
 lo=mins(rows);hi=maxs(rows);z=[tuple((x-a)/(b-a) if b>a else 0 for x,a,b in zip(row,lo,hi)) for row in rows]
 W=list(weights(len(lo)))
 out={}
 for name,chosen in groups.items():
  rr=[rows[i] for i in chosen];zz=[z[i] for i in chosen]
  if not rr:
   out[name]=dict(rows=0,front_rows=0,weight_grid_size=len(W),grid_union_rows=0,grid_front_rows=0,front_uncovered_rows=0,grid_front_fraction=None,equal_normalized_count=0,equal_unscaled_count=0,equal_overlap=0);continue
  front=front_min(zz)
  # direct enumeration rather than imported NSGA sorting
  union=set()
  for w in W:union |= best(zz,lambda r:sum(a*b/20 for a,b in zip(r,w)))
  eq=best(zz,statistics.mean);unscaled=best(rr,statistics.mean)
  out[name]=dict(rows=len(rr),front_rows=len(front),weight_grid_size=len(W),grid_union_rows=len(union),grid_front_rows=len(union&front),front_uncovered_rows=len(front-union),grid_front_fraction=len(front&union)/len(front),equal_normalized_count=len(eq),equal_unscaled_count=len(unscaled),equal_overlap=len(eq&unscaled))
 return out
h4='logic_p99_headroom_ladder_20261226';h5f='sram_pg_intermediate_area_20261226';h5h='sram_pg_reserve_policy_20261226'
front=load('pareto_front_diagnostic_20261226','aggregate.json');port=load('pareto_portfolio_static_20261226','aggregate.json')
pub4=load(h4,'public_safe.json');pub5=load(h5f,'public_summary.json')
arm_keys=['anchor','2.05','2.2','2.3','2.4','2.55']
# H4 summaries only, no coordinates read or emitted; extract exact p99s by common tape, compare joint max to public aggregate.
arms=[load(h4,f'PRIVATE_ARM_{g}_{a}.json')['mc'] for g in ('priority','conservative') for a in arm_keys]
carriers=('B_RBF','offset_RBF'); ref=load(h4,'PRIVATE_REFERENCE.json')['mc']
N=pub4['mc_n_each']
tapeids=[ref[carriers[0]][t]['tape'] for t in range(4)]
ck(len(set(tapeids))==4)
for t in range(4):ck(all(ref[m][t]['tape']==tapeids[t] and all(a[m][t]['tape']==tapeids[t] for a in arms) for m in carriers))
for models,which in [(carriers,front['task4_H4j']['view_joint']),*((tuple([m]),front['task4_H4j']['per_carrier'][m]) for m in carriers)]:
 rows=[(max(a[m][t]['delay'] for m in models for t in range(4)),max(a[m][t]['leak'] for m in models for t in range(4)),max(a[m][t]['box_exit']/N for m in models for t in range(4))) for a in arms]
 groups={'all':list(range(12))}
 for cut,k in [(3,'raw_all'),(pub4['caps_nA']['factor_plus'],'F1_all'),(pub4['caps_nA']['factor_underestimate']+tol,'F2_all')]:
  groups[k]=[i for i,a in enumerate(rows) if a[1]<=cut]
 if len(models)==2:
  groups['old_strict_joint']=[]
  # compare public old strict report and paired worst objective coordinates (only in memory).
  for i,g in enumerate(('priority','conservative')):
   for j,a in enumerate(arm_keys):
    pr=pub4['geometries'][g]['arms'][a]
    ck(not pr['qmc']['caps']['stress']['all_cap_and_speed_and_support'])
    ck(cmp_result(list(rows[i*6+j]),[pr['mc'][k]['max'] for k in ('p99_delay_ps','p99_leak_nA','box_exit_fraction')]))
 for d,k in [(2,'delay_leak'),(3,'delay_leak_support')]:
  ds=diag([r[:d] for r in rows],groups)
  for case,v in ds.items():ck(cmp_result(v,which[k]['subsets'][case]))
# H5h aggregate summaries only
M=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario','kit_area')
H=load(h5h,'PRIVATE_POLICY_LOCK.json')
rows5=load(h5h,'PRIVATE_panels.json')
A=[float(r['saving'])*100 for r in H['union']]
R={}
for r in rows5:
 k=(r['union_slot'],r['mode'],r['seed_index']);ck(k not in R and r['valid']);R[k]=r['metrics']
ck(len(R)==84)
for modes,which in [(M[:2],front['task5_H5h']['view_primary']),(M,front['task5_H5h']['view_all_three']),*((tuple([m]),front['task5_H5h']['per_mode'][m]) for m in M)]:
 rows=[(A[c],*mins([R[c,m,t] for m in modes for t in range(4)])) for c in range(7)]
 groups=dict(all=list(range(7)),raw_all=[i for i,z in enumerate(rows) if z[1]>=0 and z[2]>=0 and z[3]>=30])
 if modes==M:groups['old_strict_joint']=[i for i,z in enumerate(rows) if z[0]>=2.5 and z[1]>=8 and z[2]>=8 and z[3]>=31]
 rr=diag([tuple(-x for x in r) for r in rows],groups)
 for k,v in rr.items():ck(cmp_result(v,which['subsets'][k]))
# H5f fixed five one-per-geometry. Use scalar enumeration on metric records only.
area=[2.5,1.25,1.5,1.75,2.,2.25]*5
D={}
h5tapes={}
for r in load(h5f,'PRIVATE_panels.json'):
 for a,x in enumerate(r['records']):
  t=r['seed_index'];c=r['cell'];m=r['mode'];k=(6*c+a,m,t)
  ck(k not in D and x['valid'])
  D[k]=x['metrics']
  if t in h5tapes:ck(h5tapes[t]==x['tape'])
  else:h5tapes[t]=x['tape']
def h5raw(c,ts):return all(D[c,m,t][0]>=0 and D[c,m,t][1]>=0 and D[c,m,t][2]>=30 for m in M[:2] for t in ts)
def h5eval(cs,ts):
 ys={(c,t):mins([D[c,m,t] for m in M[:2]]) for c in cs for t in ts}
 scores=[]
 for dm,di in [(0,0),(4,1),(8,1)]:
  z=[max((area[c] for c in cs if min(ys[c,t][:2])>=dm and ys[c,t][2]>=30+di),default=0.) for t in ts]
  scores.append(z)
 ceil=min(max(min(ys[c,t][:2]) for c in cs if ys[c,t][2]>=30) for t in ts)
 a,b,d=scores
 return (min(b),min(d),min(a),ceil,statistics.mean(b),statistics.mean(a)),scores
def pareto_max(vs):
 u=list(set(vs))
 def dom(a,b):return all(x>=y for x,y in zip(a,b)) and any(x>y for x,y in zip(a,b))
 return [b for b in u if not any(dom(a,b) for a in u)]
def select_h5(ts):
 groups=[[c for c in range(6*i,6*i+6) if h5raw(c,ts)] for i in range(5)]
 sets=list(product(*groups))
 vals=[h5eval(cs,ts)[0] for cs in sets]
 f=pareto_max(vals)
 winner=max(range(len(sets)),key=lambda i:(*vals[i],round(sum(area[c] for c in sets[i]),12)))
 base=max(sets,key=lambda cs:(round(sum(area[c] for c in cs),12),sum(min(min(D[c,m,t][:2]) for m in M[:2] for t in ts) for c in cs)))
 cmp=dict(enumerated_sets=len(sets),unique_objective_vectors=len(set(vals)),pareto_vector_count=len(f),lex_winner_objectives=list(vals[winner]),eligible_rows=sum(map(len,groups)))
 return sets[winner],base,cmp,list(map(len,groups))
ts=list(range(4))
p,b,x,nb=select_h5(ts);ck(cmp_result(x,port['Task5']['development_front']))
ck(math.prod(nb)==288 and sum(nb)==16)
for t in range(4):
 pp,bb,xx,_=select_h5([s for s in ts if s!=t]);q=port['Task5']['retrospective_loto_H5f'][t]
 ck(cmp_result(xx,q['train_front']))
 for group,cs in [('baseline',bb),('pareto',pp)]:
  _,score=h5eval(cs,[t]);
  for k,v in zip(('0mV_0uA','4mV_1uA','8mV_1uA'),score):ck(cmp_result(v,q['held'][group][k]['best_area_by_tape_pct']))
# verify selection overlap with legacy reserve policy (index identities ONLY, no input values).
hrows=[6*r['cell']+r['area_index'] for r in H['union']]
ck(len(set(p)&set(hrows))==port['Task5']['held_archive_selected_slots_covered']==3)
ck(not (set(p)<=set(hrows)) and port['Task5']['held_archive_policy_fully_observed'] is False and port['Task5']['held_archive'] is None)
for n,cs in [('pareto',p),('baseline',b),('manual_reserve',tuple(hrows[i] for i in H['memberships']['reserve']))]:
 _,scores=h5eval(cs,ts)
 for k,v in zip(('0mV_0uA','4mV_1uA','8mV_1uA'),scores):ck(cmp_result(v,port['Task5']['development'][n][k]['best_area_by_tape_pct']))
# H4 LOTO full re-selection arithmetic independently on same tape paired summary, not fresh holdout.
L={(t,c):max(a[m][t]['leak'] for m in carriers) for c,a in enumerate(arms) for t in ts}
G={(t,c):min(100*(1-a[m][t]['delay']/ref[m][t]['delay']) for m in carriers) for c,a in enumerate(arms) for t in ts}
F=[1.,1.13*1.08,1/(.87*.92)]
def h4val(cs,tr,f):
 return [(max((G[t,c] for c in cs if f*L[t,c]<=3),default=None)) for t in tr]
def h4obj(cs,tr):
 out=[]
 for f in F[::-1]:
  v=h4val(cs,tr,f);out += [sum(z is not None for z in v), min((z if z is not None else -1000) for z in v)]
 out.append(min(max(3/L[t,c] for c in cs) for t in tr));return tuple(out)
h4held={k:[[] for f in F] for k in ('baseline','pareto')}
for t in ts:
 tr=[s for s in ts if s!=t]; elig=[c for c in range(12) if all(L[s,c]<=3 for s in tr)]
 sets=[cs for cs in combinations(elig,5) if any(c<6 for c in cs) and any(c>=6 for c in cs)]
 val=[h4obj(cs,tr) for cs in sets];f=pareto_max(val)
 b=max(sets,key=lambda cs:sum(statistics.mean(G[t,c] for t in tr) for c in cs))
 p=sets[max(range(len(sets)),key=lambda i:(*val[i],sum(statistics.mean(G[t,c] for t in tr) for c in sets[i])))]
 q=port['Task4']['folds'][t]
 ck(cmp_result(dict(enumerated_sets=len(sets),unique_objective_vectors=len(set(val)),pareto_vector_count=len(f),eligible_rows=len(elig),lex_winner_objectives=list(h4obj(p,tr))),q['train_front']))
 for n,cs in [('baseline',b),('pareto',p)]:
  for i,(f,k) in enumerate(zip(F,('raw','F1','F2'))):
   vv=h4val(cs,[t],f);h4held[n][i]+=vv
   ck(cmp_result(vv,q['held'][n][k]['best_relative_gain_pct_by_tape']))
for n,vec in h4held.items():
 for k,z in zip(('raw','F1','F2'),vec):
  qs=[u for u in z if u is not None];v=dict(covered_tapes=len(qs),worst_gain_if_all_four_pass=min(qs) if len(qs)==4 else None,conditional_gain_mean_among_covered_tapes=statistics.mean(qs) if qs else None)
  ck(cmp_result(v,port['Task4']['retrospective_pooled_diagnostics'][n][k]))
print(json.dumps({'scope':'Independent static scalar recompute from existing archived *summary metrics*, no raw observations or draws/model/MC calls, no candidate IDs or coordinates; not prospectivity or score evidence','assertions_passed':checks,'H4j_main_joint_front_2d':front['task4_H4j']['view_joint']['delay_leak']['subsets']['all']['front_rows'],'H4j_main_weighted_grid_2d':front['task4_H4j']['view_joint']['delay_leak']['subsets']['all']['grid_front_rows'],'H4j_main_joint_front_3d':front['task4_H4j']['view_joint']['delay_leak_support']['subsets']['all']['front_rows'],'H4j_main_weighted_grid_3d':front['task4_H4j']['view_joint']['delay_leak_support']['subsets']['all']['grid_front_rows'],'H5h_primary_front':front['task5_H5h']['view_primary']['subsets']['all']['front_rows'],'H5h_primary_weighted_grid':front['task5_H5h']['view_primary']['subsets']['all']['grid_front_rows'],'H5f_eligible_group_counts_sorted':sorted(nb),'H5f_sets_vectors_front':[x['enumerated_sets'],x['unique_objective_vectors'],x['pareto_vector_count']],'H5h_selected_rows_covered':port['Task5']['held_archive_selected_slots_covered'],'H5h_holdout_complete':False,'H4j_retrospective_F2':{k:port['Task4']['retrospective_pooled_diagnostics'][k]['F2'] for k in ['baseline','pareto']},'new_MC_calls':0,'new_model_calls':0,'adoption':False},indent=2))
