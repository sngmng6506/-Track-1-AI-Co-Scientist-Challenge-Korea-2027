"""Static audit compact law oracle aggregate arithmetic and gate upper bounds; no row recovery rerun."""
from pathlib import Path
import json,math,ast
P=Path(__file__).resolve().parents[1];Q=P/'compact_law_oracle_capacity_20261226';H=Path(__file__).resolve().parent
N=0
def need(b,s):
    global N
    if not b:raise AssertionError(s)
    N+=1
def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14)
def main():
    a=json.loads((Q/'aggregate.json').read_text());old=json.loads((H/'prior_offset_public_aggregate.json').read_text())['aggregate']
    fields=('IdVg','IdVd','Cgg');keys=('IdVg_decade','IdVd_relative','Cgg_relative')
    need(a['n']['rows']==a['p']['rows']==1200,'source row counts')
    need(a['family_order']==['IdVg decade','IdVd relative','Cgg relative'],'metric semantics')
    for i,(fam,k) in enumerate(zip(fields,keys)):
        q=a['equal_polarity'][fam];means=[a[p]['rec24_mean'][i]for p in 'np']
        need(close(q['rec24'],sum(means)/2),'equal polarity pooled mean')
        need(close(q['reduction_ratio'],q['raw']/q['rec24']),'reduction ratio')
        need(close(a['mean_thresholds'][i],.05*old[k]),'prelocked prior predictive 5% threshold')
        mean=all(x>.05*old[k]for x in means)
        need(mean==a['both_mean_exceed'][i]==False,'mean gate false')
        # Marginal maxima of all biases below individual required thresholds => no matching bias can satisfy conjunction.
        need(all(a[p]['rec24_worst_bias_p95'][i]<1e-4 and a[p]['rec24_max_abs_signed_mean'][i]<5e-5 for p in 'np'),'all bias marginal maxima below decision thresholds')
        need(a['same_bias_sign_pattern_count'][i]==0,'same bias gate necessarily empty')
        num=all(a[p]['solver_difference_mean'][i]<=.5*a[p]['rec24_mean'][i]for p in 'np')
        need(num==a['not_solver_dominated'][i],'solver diagnostic gate')
        for p in 'np':
            # Reverse triangle inequalities for averages of absolute residuals.
            need(abs(a[p]['rec24_mean'][i]-a[p]['rec64_mean'][i])<=a[p]['solver_difference_mean'][i]+1e-14,'solver difference consistent with MAE')
            need(all(math.isfinite(a[p][q][i]) and a[p][q][i]>=0 for q in ('rec24_mean','rec64_mean','solver_difference_mean','rec24_worst_bias_p95','rec24_max_abs_signed_mean')),'finite nonnegative summaries')
    need(a['warp_warranted'] is False and a['official_score_verified'] is False and a['no_new_fit'] is True,'no equation warp / no scorer, geometry predictor not fitted')
    # Source uses imported exact old public functions selected via AST: verify names and absence of a geometry predictor fit.
    t=ast.parse((Q/'audit.py').read_text())
    names={x.attr for x in ast.walk(t) if isinstance(x,ast.Attribute)}
    need(not (names&{'fit','predict','fit_transform','backward','optimizer'}),'no learned fit in audit script')
    out={'scope':'Static independent oracle aggregate arithmetic/upper bound gate and source review only, no same-row recovery reexecution. Oracle uses supplied observed response; per-row inversion is not held prediction. No learned geometry predictor fit.',
      'checks':N,'all_pass':True,'all_mean_materiality_gates_fail':True,'all_shared_signed_bias_gates_fail':True,'warp_warranted':False,'no_new_auditor_model_calls':True,'official_score_verified':False}
    (H/'oracle_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
