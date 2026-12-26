"""Read-only independent exact set enumeration on archived Task5 development records.
No new model/evaluator calls, no candidate coordinate/training row or private proof hash outputs.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import hashlib,json,math
P=Path(__file__).resolve().parents[1]
Q=P/'sram_finite_library_selector_20261226'
D=P/'sram_pg_intermediate_area_20261226'
C=P/'sram_reviewer_mixed_portfolio_20261226'
R=P/'sram_reviewer_mixed_export_20261226/OWNER_ONLY_NOT_SUBMISSION'
MODE=('kit_area','full_geometry_residual','upper_marginal_nested_bc_p95_scenario')
AREA=(2.50,1.25,1.50,1.75,2.00,2.25)
ALL=[(a,c) for a in range(6) for c in range(5)]
N=0
def need(b,label):
    global N
    if not b: raise AssertionError(label)
    N+=1
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def near(a,b):return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)
def reccompare(x,y):
    if isinstance(x,dict):
        need(set(x)==set(y),'aggregate keys')
        for k in x:reccompare(x[k],y[k])
    elif isinstance(x,list):
        need(len(x)==len(y),'aggregate vector length')
        for a,b in zip(x,y):reccompare(a,b)
    elif isinstance(x,(str,bool)) or x is None:need(x==y,'aggregate categorical')
    else:need(near(x,y),'aggregate numerical')
def main():
    a=read(Q/'aggregate_public_safe.json')
    lock=read(C/'PRIVATE_POLICY_LOCK.json') # membership/immutable bindings only
    d=read(D/'PRIVATE_panels.json')
    h=read(D/'public_summary.json')['conditions']
    # Prior independent archive audit already independently reconstructed all30 support;
    # compare recorded aggregate support exact here without repeating training/NN calculation.
    need(all(h[str(x/100)]['nominal_nn_supported']==5 for x in AREA),'archive all30 support')
    for p,expected in lock['private_bindings'].items():need(sha(p)==expected,'current immutable membership source bindings')
    mode_data={};tapes=Counter()
    metrics={}
    for r in d:
        m=MODE.index(r['mode']);t=r['seed_index'];c=r['cell']
        need((m,t,c) not in mode_data and 0<=t<4 and 0<=c<5,'dev record uniqueness')
        need(r['complete'] and len(r['records'])==6,'complete 6 level record')
        mode_data[m,t,c]=True
        for ai,q in enumerate(r['records']):
            need(q['valid'] and len(q['metrics'])==3 and all(math.isfinite(v) for v in q['metrics']),'valid finite model summaries')
            metrics[ai,c,m,t]=q['metrics'];tapes[t,q['tape']]+=1
    need(len(mode_data)==60 and len(metrics)==360 and len(tapes)==4,'all archived records present')
    need({t for t,_ in tapes}==set(range(4)) and len({v for _,v in tapes})==4 and set(tapes.values())=={90},'same tape across modes/rows, four distinct tapes')
    def raw(k,m,t):
        r=metrics[*k,m,t];return r[0]>=0 and r[1]>=0 and r[2]>=30
    def strict(k,m,t):
        r=metrics[*k,m,t];return r[0]>=8 and r[1]>=8 and r[2]>=31
    # 4-bit masks independent from original ndarray reduction, one candidate must satisfy both primary modes.
    mask={k:sum(1<<t for t in range(4) if raw(k,1,t) and raw(k,2,t)) for k in ALL}
    ns={k:AREA[k[0]]>=2.5 and all(strict(k,m,t) for m in range(3) for t in range(4)) for k in ALL}
    levels={}
    for ai,area in enumerate(AREA):
        ks=[(ai,c) for c in range(5)]
        z=[mask[k] for k in ks]
        union=z[0]|z[1]|z[2]|z[3]|z[4]
        n=sum(v==15 for v in z)
        need(n==h[str(area/100)]['supported_primary_raw_all8_cells'],'prior dev all-primary parity')
        levels[str(area)]={'evaluated_rows':5,'supported_rows':5,'primary_raw_row_tape_passes':sum(v.bit_count() for v in z),'primary_raw_any_tape_rows':sum(v>0 for v in z),'primary_raw_all4_rows':n,'primary_tapes_any_row':union.bit_count(),'upper_marginal_p95_raw_row_tape_passes':sum(raw(k,2,t) for k in ks for t in range(4)),'naive_raw_row_tape_passes':sum(raw(k,0,t) for k in ks for t in range(4)),'old_strict_area_guard_rows':sum(ns[k] for k in ks)}
    reccompare(levels,a['area_level_evidence'])
    eligible=[k for k in ALL if mask[k]!=0]
    current=tuple(sorted((v['area_index'],v['cell']) for v in lock['policies']['mixed']))
    need(len(current)==len(set(current))==5 and len({c for _,c in current})==4,'existing five mixed policy')
    # Match exact current membership to old private frozen export (schema label names only, no coordinates output).
    fallback=tuple(k for k in current if AREA[k[0]]==1.25)
    need(len(fallback)==1 and mask[fallback[0]]==15,'current retained fallback all4')
    fb=fallback[0]
    def calc(keys):
        p=[];best=[]
        for t in range(4):
            vv=[AREA[k[0]] for k in keys if mask[k]&(1<<t)]
            p.append(len(vv));best.append(max(vv,default=0.0))
        return {'best_area_pct':best,'passing_counts':p,'any_feasible_tapes':sum(v>0 for v in p),'worst_best_area_pct':min(best),'mean_best_area_pct':sum(best)/4,
                'min_passing_slots':min(p),'total_passing_slots':sum(p),'geometry_groups':len({c for a,c in keys}),'old_strict_full_guard_count':sum(ns[k] for k in keys)}
    def objective(z):return tuple(z[k] for k in ('worst_best_area_pct','mean_best_area_pct','min_passing_slots','total_passing_slots','geometry_groups'))
    cm=calc(current);env=calc(ALL)
    best_obj=None;winner=None;nb=0
    # Enumerate all 5-subsets without constructing result-specific fallback pool.
    for keys in combinations(eligible,5):
        if fb not in keys:continue
        if len({c for a,c in keys})<4:continue
        if not any(AREA[aa]<=1.5 and cc!=fb[1] and mask[aa,cc]==15 for aa,cc in keys):continue
        z=calc(keys)
        if z['any_feasible_tapes']!=4:continue
        nb+=1;o=objective(z)
        if best_obj is None or o>best_obj: best_obj=o;winner=keys
    need(nb>0 and winner is not None,'nonempty feasible set enumeration')
    best=calc(winner)
    reccompare(cm,a['current_mixed']);reccompare(env,a['unrestricted_full_library_upper_envelope']);reccompare(best,a['best_admissible_development'])
    need(nb==a['enumerated_admissible_five_sets'] and len(eligible)==a['partial_or_full_individual_eligible_rows'],'exact enumeration count')
    need(sum(v==15 for v in mask.values())==a['individual_all4_primary_rows'],'old all4 eligibility count')
    need(a['library_actual_rows']==a['supported_rows']==30 and a['development_helper_calls']==360 and a['draws_per_existing_call']==2000 and a['development_tape_count']==4,'archive counts')
    def gate(z):
        return z['any_feasible_tapes']>=cm['any_feasible_tapes'] and z['worst_best_area_pct']>=cm['worst_best_area_pct'] and (z['worst_best_area_pct']-cm['worst_best_area_pct']>=.25 or z['mean_best_area_pct']-cm['mean_best_area_pct']>=.25)
    need(gate(best)==a['material_dev_gate'] and gate(env)==a['unrestricted_upper_bound_gate'],'dev material and unrestricted upper gate')
    need(near(best['worst_best_area_pct']-cm['worst_best_area_pct'],a['material_worst_improvement_pp']) and near(best['mean_best_area_pct']-cm['mean_best_area_pct'],a['material_mean_improvement_pp']) and near(env['mean_best_area_pct']-cm['mean_best_area_pct'],a['unrestricted_mean_improvement_upper_pp']),'material improvement arithmetic')
    need(a['new_eval_calls']==0 and a['previous_fresh_outcomes_read'] is False and a['old_strict_unchanged'] is True and a['adopted'] is a['official_score_verified'] is False,'no new model calls/adoption')
    if not a['material_dev_gate']:
        need(not (Q/'PRIVATE_FROZEN_SELECTION.json').exists(),'no new candidate selection emitted')
        need(a['decision']==('STOP_NO_MATERIAL_DEV_GAIN' if gate(env) else 'STOP_UNRESTRICTED_LIBRARY_UPPER_BOUND_FAILS'),'stop classification')
    out={'scope':'static independent exhaustive same-development-bank enumeration and aggregate arithmetic only; input support based on prior independent archive checks; no model rerun or actual score',
         'independent_checks':N,'all_pass':True,'eligible_rows':len(eligible),'enumerated_sets':nb,'material_dev_gate':gate(best),'unrestricted_upper_bound_gate':gate(env),
         'best_minus_current_worst_pp':best['worst_best_area_pct']-cm['worst_best_area_pct'],'best_minus_current_mean_pp':best['mean_best_area_pct']-cm['mean_best_area_pct'],
         'envelope_minus_current_worst_pp':env['worst_best_area_pct']-cm['worst_best_area_pct'],'envelope_minus_current_mean_pp':env['mean_best_area_pct']-cm['mean_best_area_pct'],
         'official_score_verified':False,'adopted':False,'no_new_model_calls':True,'no_private_values_emitted':True}
    (Path(__file__).resolve().parent/'sram_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
