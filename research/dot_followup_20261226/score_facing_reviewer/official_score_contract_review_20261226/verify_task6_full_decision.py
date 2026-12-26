"""Static Task6 full common-RMS decision receipt checks, no learner or helper rerun."""
from pathlib import Path
import json,csv,math,statistics
P=Path('track1_private').resolve();D=P/'wac_common_rms_decision_20261226';OUT=Path(__file__).resolve().parent
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def close(a,b,m):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),m)
def load(p):return json.loads(Path(p).read_text())
def main():
    a=load(D/'aggregate.json');old=load(P/'wac_fixed_recipe_regret_20261226'/'aggregate.json');ind=load(P/'task6_committee_independent_20261226'/'aggregate.json')
    log=[json.loads(s.split(' ',1)[1]) for s in (D/'run.log').read_text().splitlines() if s.startswith('AGGREGATE ')]
    need(len(log)==1 and log[0]==a,'final exact log')
    need((a['contexts'],a['depth_grid_count'],a['prior_fit_scenarios'],a['full_training_rows_per_polarity'])==(15,21,25,800),'locked model grid')
    need(a['tabm_seed_base']==2026122611450 and a['tabm_seed_offset_full']==2000,'locked full fit seed')
    need(a['full_old_held_cells']==8 and a['old_held_parity_max']<=1e-13 and a['old_committee_metric_parity_max']<=1e-12,'old replay receipt')
    need(not a['adopted'] and not a['actual_regret_available'] and a['old_R4_unchanged'],'no hidden/adopted')
    s=(D/'audit.py').read_text()
    for tok in ("A.fit(z,zg,Y,X,Xg,d,depth,seed,A.GRID[1],[256],receive,shared)","C.fit(C.prepare(z,zg,Y,X,Xg,d,depth),C.GRID[0])","np.linspace(0.,1.,21)","np.argmin(T[0],axis=1)","rr=100*(t/t.min(axis=-1,keepdims=True)-1.)","all((p,'official_direct_CP')in cp for p in 'np')","official_class(baselinesrc)","np.array_equal(delays['restricted'],T[0])","need(before=={str(p):sha(p)for p in paths}"):
        need(tok in s,'source contract')
    for p,d in a['matched_diagnostics'].items():
        need(p in 'np' and d['train_rows']==800 and d['steps']==256*7 and d['paired_architecture_params']==3456 and d['core_anchor_share_total_closures'],'full paired training budget/closures')
        need(d['direct_valid'] and 0<d['direct_iterations']<=2000,'direct baseline physical validity')
    need(a['official_direct_valid'],'direct full baseline valid')
    models=a['models'];need(models==['restricted','classical3_Ridge','TabM_standard','TabM_common_RMS','official_direct_CP'],'models complete')
    ch=a['depth_changes'];names=['old_point','old_pointwise_minimax',*models[1:]]
    need(set(ch)==set(names) and ch['old_point']==dict(changed_vs_old=0,mean_abs_depth_change_vs_old=0.,max_abs_depth_change_vs_old=0.),'choice matrix')
    # Compare latest private grid indices to independently schema-audited old fixed 15-row provisional CSV.
    q=load(D/'PRIVATE_depth_diagnostic.json');ix=q['grid_indices_0_to_20'];need(len(ix)==15 and all(isinstance(i,int) and 0<=i<=20 for i in ix) and not q['adopted'],'private indices')
    path=P/'task6_primary_provisional_20261226'/'TASK6_FULLFULL_FIXED_RECIPE_PRIVATE_NOT_SUBMISSION.csv'
    with path.open(newline='') as f:oldix=[round(float(r['best_depth'])*20) for r in csv.DictReader(f)]
    need(len(oldix)==15,'old private indices')
    dif=[abs(i-j) for i,j in zip(ix,oldix)];d=ch['TabM_common_RMS']
    need(d['changed_vs_old']==sum(x>0 for x in dif),'exact RMS change count')
    close(d['mean_abs_depth_change_vs_old'],statistics.mean(dif)*.05,'exact RMS mean depth change')
    close(d['max_abs_depth_change_vs_old'],max(dif)*.05,'exact RMS max depth change')
    for v in ch.values():
        n=v['changed_vs_old'];mean=v['mean_abs_depth_change_vs_old'];mx=v['max_abs_depth_change_vs_old']
        need(0<=n<=15 and 0<=mean<=mx<=1 and mean+1e-12>=n*.05/15 and mean<=n*mx/15+1e-12,'depth difference bounds')
        close(mean*15*20,round(mean*15*20),'integer grid movement sum')
        close(mx*20,round(mx*20),'integer max grid movement')
    # Existing primary and minimax old committee metrics must match exact previous saved scalar summaries.
    sen=a['prior_25_scenario_sensitivity'];old_map={'old_point':'primary','old_pointwise_minimax':'robust'}
    need(set(sen)==set(names),'committee keys')
    for arm,k in old_map.items():
        for q,x in old[k].items():close(x,sen[arm][q],'archived old regret')
    need(ch['old_pointwise_minimax']['changed_vs_old']==old['changed_contexts']==ind['changed_rows'],'old minimax count')
    cross=a['model_specific_regret'];need(set(cross)==set(models),'matrix model keys')
    for model,choices in cross.items():
        need(set(choices)==set(names),'matrix choice keys')
        own='old_point' if model=='restricted' else model
        selfrec=choices[own]
        need(selfrec['mean_pct']==selfrec['max_context_pct']==selfrec['median_pct']==0 and selfrec['contexts_over_point3']==0,'own optimum diagonal zero')
        for arm,r in choices.items():
            need(0<=r['mean_pct']<=r['max_context_pct'] and 0<=r['median_pct']<=r['max_context_pct'] and 0<=r['contexts_over_point3']<=15 and r['mean_pct']+1e-12>=r['contexts_over_point3']*.3/15,'cross regret summary bounds')
            # Own-optimal minimizes depth-zero relative mean delay in its model.
            need(r['mean_delay_change_vs_zero_pct']+1e-12>=selfrec['mean_delay_change_vs_zero_pct'],'own optimum delay dominance')
    for arm,r in sen.items():
        need(0<=r['mean_worst_model_pct']<=r['worst_context_pct'] and 0<=r['mean_over_25_model_means_pct']<=r['mean_worst_model_pct'] and 0<=r['median_model_mean_pct']<=r['mean_worst_model_pct'] and 0<=r['models_at_most_0p3_mean']<=25 and 0<=r['contexts_max_regret_at_most_0p3']<=15,'committee summary bounds')
        close(r['mean_full_model_pct'],cross['restricted'][arm]['mean_pct'],'committee row full model mean')
        close(r['max_per_context_marginal_price_pct'],cross['restricted'][arm]['max_context_pct'],'committee row full model max')
    out={'scope':'Static source and aggregate matrix invariants, archived primary/minimax replay arithmetic, private RMS index count vs old primary. No delay vectors retained, so not independently recomputed cross-regret values; no model calls or choices output.',
         'checks_passed':count,'models':len(models),'contexts':15,'cross_diagonal_zero':True,'RMS_changed_contexts':ch['TabM_common_RMS']['changed_vs_old'],'RMS_worst_old_committee_regret_pct':sen['TabM_common_RMS']['mean_worst_model_pct'],'old_primary_worst_committee_regret_pct':sen['old_point']['mean_worst_model_pct'],'adopted':False,'actual_regret_available':False}
    (OUT/'task6_full_decision_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
