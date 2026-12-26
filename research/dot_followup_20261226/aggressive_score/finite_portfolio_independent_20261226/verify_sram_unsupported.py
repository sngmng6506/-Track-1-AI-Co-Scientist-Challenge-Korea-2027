"""Static exact provenance, dev subset choice and fresh tape gate for unsupported diagnostic.
No model/simulator calls; no candidate coordinates, IDs or private digests emitted.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import hashlib,json,math
P=Path(__file__).resolve().parents[1];D=P/'sram_pg_intermediate_area_20261226';T=P/'sram_high_area_trust_projection_20261226'
Q=P/'sram_high_area_unsupported_minimal_diag_20261226';M=P/'sram_reviewer_mixed_portfolio_20261226'
PM=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario');N=0
def need(x,k):
    global N
    if not x:raise AssertionError(k)
    N+=1
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(a,b):
    if isinstance(a,dict):need(set(a)==set(b),'aggregate fields');[compare(v,b[k]) for k,v in a.items()]
    elif isinstance(a,list):need(len(a)==len(b),'aggregate vectors');[compare(x,y)for x,y in zip(a,b)]
    elif isinstance(a,(bool,str)) or a is None:need(a==b,'aggregate flags')
    else:need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),'aggregate numbers')
def tape_scan(obj,out):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(v,str) and k in ('tape','tape_sha256') and len(v)==64:out.add(v)
            elif isinstance(v,(list,dict)):tape_scan(v,out)
    elif isinstance(obj,list):
        for v in obj:tape_scan(v,out)
def main():
    l=read(Q/'PRIVATE_FOUR_ARM_LOCK.json');pd=read(Q/'PRIVATE_dev_panels.json');a=read(Q/'aggregate_public_safe.json')
    tr=read(T/'PRIVATE_INPUT_LOCK.json');old=read(M/'PRIVATE_POLICY_LOCK.json')
    for p,h in l['private_bindings'].items():need(sha(p)==h,'unchanged upstream binding')
    need(l['rows'][5:]==[x for x in tr['rows'] if x['fraction']==.25],'exact four input-only prior variants')
    need(tr['current']==old['policies']['mixed'],'current mixed membership')
    need(l['incumbent_ids']==list(range(5)) and l['speculative_ids']==list(range(5,9)),'frozen row partition')
    need(all(x['nominal_legal'] and not x['nominal_support'] for x in l['rows'][5:]) and all(x['nominal_support'] for x in l['rows'][:5]),'support failure remains explicit')
    need(l['dev_seeds']==[2026122621,2026122622,2026122623,2026122624] and l['fresh_seeds']==[202612267109,202612267110,202612267111,202612267112] and not set(l['dev_seeds'])&set(l['fresh_seeds']),'fixed disjoint seeds')
    rows=l['rows'];geo=[tuple(x['geometry'])for x in rows];area=[100*x['saving']for x in rows];sup=[x['nominal_support']for x in rows]
    need(len({(tuple(x['geometry']),tuple(x['widths']))for x in rows})==len(rows)==9,'exact unique designs')
    # Previously checked projection static validation covers exact geometry/intervention/NN.
    # Rebind five original incumbent exact archived rows through current known membership.
    for i,x in enumerate(old['policies']['mixed']):
        need(rows[i]['saving']==x['saving'],'incumbent area recipe unchanged')
    p={};tapes={};oldp=read(D/'PRIVATE_panels.json')
    mapping={(x['area_index'],x['cell']):i for i,x in enumerate(old['policies']['mixed'])}
    for rec in oldp:
        if rec['mode'] not in PM:continue
        for ai,x in enumerate(rec['records']):
            k=(ai,rec['cell'])
            if k not in mapping:continue
            m=PM.index(rec['mode']);t=rec['seed_index'];i=mapping[k]
            need(x['valid'] and (m,t,i) not in p,'old dev row valid/unique')
            p[m,t,i]=(x['metrics'],x['box'])
            need(tapes.setdefault(t,x['tape'])==x['tape'],'old dev common tapes')
    need(len(p)==40 and len(set(tapes.values()))==4,'old dev incumbent bank exact')
    def decode(records,slots,prior=None):
        s={};tt=dict(prior or {})
        for x in records:
            m=PM.index(x['mode']);t=x['seed_index'];i=x['slot']
            need(x['valid'] and (m,t,i) not in s and i in slots and 0<=t<4,'new helper row valid/unique')
            need(len(x['metrics'])==3 and all(math.isfinite(v)for v in x['metrics']) and 0<=x['box_exit']<=2000,'new metrics/box count')
            s[m,t,i]=(x['metrics'],x['box_exit'])
            need(tt.setdefault(t,x['tape'])==x['tape'],'shared exact paired tape')
        need(len(s)==8*len(slots) and len(set(tt.values()))==4,'full paired bank')
        return s,tt
    v,td=decode(pd,list(range(5,9)),tapes);need(tapes==td,'new dev tape hash exact original')
    p.update(v);need(len(p)==72,'complete dev union 9 rows')
    def passed(data,i,t,threshold=(0,0,30)):
        return all(all(v>=th for v,th in zip(data[m,t,i][0],threshold))for m in (0,1))
    def summary(data,ids):
        pp=[[i for i in ids if passed(data,i,t)]for t in range(4)];b=[max((area[i]for i in q),default=0.)for q in pp];cnt=[len(q)for q in pp]
        st=(8,8,31)
        return dict(area_histogram_pct={str(round(k,6)):v for k,v in sorted(Counter(area[i]for i in ids).items())},
          actual_rows=len(ids),geometry_groups=len({geo[i]for i in ids}),unsupported_rows=sum(not sup[i]for i in ids),
          passing_counts=cnt,best_area_pct=b,any_feasible_tapes=sum(x>0 for x in cnt),worst_best_area_pct=min(b),mean_best_area_pct=sum(b)/4,
          minimum_passing_slots=min(cnt),total_passing_slots=sum(cnt),fixed_all8_primary_raw_rows=sum(all(i in q for q in pp)for i in ids),
          primary_strict_circuit_all8_rows=sum(all(passed(data,i,t,st)for t in range(4))for i in ids),full_old_strict_admission=sum(area[i]>=2.5 and sup[i] and all(passed(data,i,t,st)for t in range(4))for i in ids),
          modeled_any_input_box_exit_mean_pct=100*sum(data[m,t,i][1]for i in ids for t in range(4)for m in (0,1))/(2000*8*len(ids)))
    def obj(s):return tuple(s[k]for k in ('worst_best_area_pct','mean_best_area_pct','minimum_passing_slots','total_passing_slots','geometry_groups'))
    def gate(a,b):return a['any_feasible_tapes']>=b['any_feasible_tapes'] and a['worst_best_area_pct']>=b['worst_best_area_pct'] and (a['worst_best_area_pct']-b['worst_best_area_pct']>=.25 or a['mean_best_area_pct']-b['mean_best_area_pct']>=.25)
    ci=tuple(range(5));fallback=next(i for i in ci if area[i]==1.25);champ=next(i for i in ci if area[i]==2.0)
    cm=summary(p,ci);best=None;winner=None;nb=0
    for ids in combinations(range(9),5):
        if fallback not in ids or champ not in ids or len({geo[i]for i in ids})<4:continue
        if not any(i in ci and geo[i]!=geo[fallback] and area[i]<=1.5 and all(passed(p,i,t)for t in range(4))for i in ids):continue
        z=summary(p,ids)
        if z['any_feasible_tapes']!=4:continue
        nb+=1
        if best is None or obj(z)>obj(best):best=z;winner=ids
    need(nb==a['admissible_portfolios'] and winner is not None,'exact independent 5-row optimization')
    compare(cm,a['incumbent_dev']);compare(best,a['best_exploratory_dev']);need(gate(best,cm)==a['material_dev_gate'],'dev gate arithmetic')
    arms=[]
    for i in range(5,9):
        x=rows[i]
        rec=[p[m,t,i][0]for m in (0,1)for t in range(4)]
        arms.append(dict(direction=x['direction'],fraction=x['fraction'],saving_pct=area[i],nominal_legal=True,nominal_support=False,
           primary_joint_raw_passing_tapes=sum(passed(p,i,t)for t in range(4)),
           raw_by_mode_counts={name:sum(all(v>=th for v,th in zip(p[m,t,i][0],(0,0,30)))for t in range(4))for m,name in enumerate(PM)},
           worst_joint_margin_mV=min(min(z[:2])for z in rec),worst_read_slack_uA=min(z[2]for z in rec)-30,
           mean_modeled_box_exit_pct=100*sum(p[m,t,i][1]for m in (0,1)for t in range(4))/(8*2000)))
    compare(arms,a['arms'])
    need(a['dev_calls']==32 and a['modeled_development_draws']==64000 and a['invalid_dev_calls']==0,'development budget')
    if a['material_dev_gate']:
        f=read(Q/'PRIVATE_FRESH_POLICY_LOCK.json')
        need(f['source_lock_sha256']==sha(Q/'PRIVATE_FOUR_ARM_LOCK.json') and f['dev_panel_sha256']==sha(Q/'PRIVATE_dev_panels.json'),'fresh policy frozen exact dev provenance')
        need(tuple(f['incumbent_ids'])==ci and tuple(f['exploratory_ids'])==winner and f['fresh_seeds']==l['fresh_seeds'],'frozen fresh portfolio equals independent dev winner')
        # Prior membership and independent tape fingerprint checks only; no model calls.
        prior=set(tapes.values())
        old_banks=[D,P/'sram_pg_reserve_policy_20261226',P/'sram_pg_provisional_portfolio_20261226',P/'sram_reviewer_mixed_portfolio_20261226',P/'sram_constraint_continuation_20261226',P/'sram_pareto_search_20261226',P/'sram_pareto_budget_racing_20261226',P/'sram_trust_pareto_20261226',P/'sram_nonlinear_mc']
        for folder in old_banks:
            for fp in folder.glob('**/*.json'):
                tape_scan(read(fp),prior)
        fu=sorted(set(ci)|set(winner));pf=read(Q/'PRIVATE_fresh_panels.json')
        fv,tf=decode(pf,fu);need(not set(tf.values())&prior,'fresh tape fingerprints distinct prior scanned banks')
        cf=summary(fv,ci);bf=summary(fv,winner);compare(cf,a['incumbent_fresh']);compare(bf,a['exploratory_fresh'])
        need(len(pf)==a['fresh_calls']==8*len(fu)<=80 and len(pf)*2000==a['fresh_modeled_draws'] and a['invalid_fresh_calls']==0,'fresh exact dedup budget')
        need(gate(bf,cf)==a['material_fresh_gate'],'fresh fixed portfolio gate')
        need(a['decision']==('MODEL_ONLY_UNSUPPORTED_DISTINCTION_STOP' if gate(bf,cf) else 'HOLD_NO_FRESH_DISTINCTION_STOP'),'stop decision')
        diag_path=Q/'fresh_selected_diagnostic_public_safe.json'
        if diag_path.exists():
            ids=[i for i in winner if not sup[i]];need(len(ids)==1,'single speculative chosen row')
            k=ids[0]; aw=[fv[m,t,k][0]for m in (0,1)for t in range(4)]
            z=rows[k]
            diag=dict(direction=z['direction'],fraction=z['fraction'],area_saving_pct=area[k],nominal_support=False,
                 fresh_worst_joint_margin_mV=min(min(v[:2])for v in aw),fresh_worst_read_slack_uA=min(v[2]for v in aw)-30,
                 fresh_mean_modeled_box_exit_pct=100*sum(fv[m,t,k][1]for m in (0,1)for t in range(4))/(8*2000),new_model_calls=0,adopted=False)
            compare(diag,read(diag_path))

    else:
        need(a['fresh_calls']==0 and not (Q/'PRIVATE_FRESH_POLICY_LOCK.json').exists(),'no fresh after dev failure')
        cf=bf=None;prior=set()
    need(a['support_fail_rows']==4 and a['official_score_verified'] is a['adopted'] is False,'no adoption, support remains failed')
    out={'scope':'Independent static private receipt arithmetic/lineage/selection only, no new model calls. Speculative rows never qualified irrespective modeled raw passes.',
         'checks':N,'all_pass':True,'admissible_dev_sets':nb,'dev_gate':a['material_dev_gate'],'fresh_gate':a.get('material_fresh_gate'),
         'dev_worst_mean_improvement_pp':[best['worst_best_area_pct']-cm['worst_best_area_pct'],best['mean_best_area_pct']-cm['mean_best_area_pct']],
         'fresh_worst_mean_improvement_pp':[bf['worst_best_area_pct']-cf['worst_best_area_pct'],bf['mean_best_area_pct']-cf['mean_best_area_pct']] if cf else None,
         'prior_tape_digests_checked_count':len(prior),'total_new_helper_calls_in_worker':a['dev_calls']+a['fresh_calls'],'no_new_auditor_model_calls':True,'no_private_values_emitted':True,'adopted':False,'official_score_verified':False}
    (Path(__file__).resolve().parent/'sram_unsupported_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
