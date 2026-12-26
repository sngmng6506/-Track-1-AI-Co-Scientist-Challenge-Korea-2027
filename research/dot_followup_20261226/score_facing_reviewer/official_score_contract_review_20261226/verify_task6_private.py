"""Static private Task6 CSV schema and receipt check; never output row values or digest."""
from pathlib import Path
import csv,json,hashlib,math,re,stat
P=Path('track1_private').resolve();D=P/'task6_primary_provisional_20261226';OUT=Path(__file__).resolve().parent
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def close(a,b,m):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),m)
def main():
    (template,)=Path('track1_in/extracted').glob('*/submission_templates/task6_wac.csv');kit=template.parent.parent
    spec=load(kit/'data'/'spec.json')
    with template.open(newline='',encoding='utf-8-sig') as f:
        r=csv.reader(f);header=next(r);need(not list(r),'header-only template')
    need(header==['case','W','best_depth','delay_change_pct'],'template schema')
    dst=D/'TASK6_FULLFULL_FIXED_RECIPE_PRIVATE_NOT_SUBMISSION.csv';b=load(D/'PRIVATE_BINDING_NOT_SUBMISSION.json')
    need(sha(dst)==b['private_csv_sha256'] and all(sha(p)==s for p,s in b['private_input_bindings'].items()),'exact private bindings')
    need(stat.S_IMODE(dst.stat().st_mode)==0o600,'private mode')
    with dst.open(newline='') as f:
        r=csv.DictReader(f);rows=list(r);need(r.fieldnames==header and len(rows)==15,'output schema')
    ctx=[(c,float(w)) for c in spec['wac_cases'] for w in spec['wac_widths_nm']]
    need(len(ctx)==15 and len({(c['case'],w) for c,w in ctx})==15,'specified cases/widths')
    for row,(case,w) in zip(rows,ctx):
        need(row['case']==case['case'] and float(row['W'])==w,'exact case order')
        need(all(re.fullmatch(r'-?\d+\.\d{4}',row[k]) for k in header[1:]),'four decimals')
        dep=float(row['best_depth']);delta=float(row['delay_change_pct'])
        need(0<=dep<=1 and any(abs(dep-i/20)<=1e-12 for i in range(21)) and math.isfinite(delta) and delta<=1e-12,'grid and delay sign')
        # Official context geometry (public spec only), no model evaluation.
        g=dict(spec['reference_device'],Tsp=case['Tsp'],ksp=case['ksp'],W=w)
        need(all(spec['bounds'][k][0]<=g[k]<=spec['bounds'][k][1] for k in spec['bounds']),'geometry bounds')
        need(spec['irds']['CPP_nm']-g['Lg']-2*g['Tsp']-2>=spec['process_rules']['min_contact_length_nm'],'contact length')
        need(g['Vth0']==spec['reference_device']['Vth0'],'fixed reference Vth0')
    a=load(D/'aggregate.json');primary=load(P/'wac_fixed_recipe_regret_20261226'/'aggregate.json');ind=load(P/'task6_committee_independent_20261226'/'aggregate.json')
    need(a['template_header']==header and a['template_rows']==0 and a['private_output_rows']==len(rows) and a['unique_case_width_contexts']==15,'receipt structure')
    need(a['official_order_exact'] and a['columns_exact'] and a['finite_grid_range_pass'] and a['baseline_relative_delay_formula_unscored'] and a['all_context_geometry_contact_and_vth0_pass'],'receipt format claims')
    need(a['primary_fullfull_grid_argmin_reproduced_15_of_15'] and a['independent_primary_indices_match_15_of_15'] and a['independent_robust_indices_match_15_of_15'],'replay receipt indices (not rerun)')
    need(a['archived_primary_aggregate_max_abs_delta']<=1e-12 and a['archived_independent_aggregate_max_abs_delta']<=1e-12 and a['independent_modeled_delay_max_relative_delta']<=1e-12 and a['independent_relative_delay_change_max_abs_delta_pct']<=1e-10,'replay receipts tolerance')
    need((a['scenario_count'],a['modeled_context_count'],a['grid_depth_count'],a['positive_finite_helper_delay_values'])==(25,15,21,7875)==(*ind['array_shape'],ind['positive_finite_count']),'scenario counts')
    close(a['primary_worst_modeled_scenario_mean_grid_regret_pct'],primary['primary']['mean_worst_model_pct'],'primary regret archive')
    close(a['primary_worst_modeled_scenario_mean_grid_regret_pct'],ind['primary']['worst_scenario_mean'],'independent regret archive')
    close(a['primary_mean_modeled_scenario_mean_grid_regret_pct'],primary['primary']['mean_over_25_model_means_pct'],'mean regret archive')
    close(a['pointwise_minimax_worst_modeled_scenario_mean_grid_regret_pct'],primary['robust']['mean_worst_model_pct'],'minimax regret archive')
    need(a['historical_held_cells_metric_parity']==primary['old_cells_checked'] and a['historical_held_gates_passed']==primary['old_gates_passed']==56 and a['historical_held_gates_total']==primary['old_gates_total']==56,'archive historical gates')
    need(a['primary_provisional_only'] and not a['prior_minimax_gate'] and not a['original_R4_reproduced'] and not a['adopted'] and not a['submitted'],'no adoption/submission/reproduction')
    out={'scope':'Static private input/CSV bindings, format/context checks and aggregate receipt arithmetic, no model calls/CSV values emitted','checks_passed':count,'rows':15,'grid_points':21,'modeled_regret_pct':a['primary_worst_modeled_scenario_mean_grid_regret_pct'],'model_replay_receipt_only':True,'schema_ok':True,'adopted':False,'official_score_verified':False}
    (OUT/'task6_schema_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
