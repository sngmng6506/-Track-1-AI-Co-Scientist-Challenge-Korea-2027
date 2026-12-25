"""Descriptive extraction from the locked H4b aggregate only; no model or data rerun."""
from pathlib import Path
import json,hashlib,math
HERE=Path(__file__).resolve().parent
source=HERE.parent/'logic_observed_electrostatics/aggregate.json'
s=json.loads(source.read_text())
prior=json.loads((HERE.parent/'task2_observed_offset/aggregate.json').read_text())
counts={r['polarity']:r['disjoint_pairs']for r in prior['cells']if r['knob']=='logN' and r['view']=='all_legal'}
assert counts=={'n':7,'p':11} and s['memberships']==206 and s['qualified_cells']==13
out={'scope':'Preexisting held secant aggregates only, no re-pairing or experiment; confounded nominal synthetic labels, no joint/circuit effect','source_aggregate_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'pair_sha256':s['pair_sha256'],'logN_pairs':counts,'n_logN':'ABSTAIN (<10)','p_logN':None,'p_comparison':{}}
for axis,di in [('logN','official'),('Tsh','opposite'),('Lg','official')]:
    r=next(r for r in s['cells']if r['axis']==axis and r['polarity']=='p' and r['view']=='all_legal');z=r['directions'][di];m=z['metrics']
    out['p_comparison'][axis]={'orientation':di,'pairs':r['pairs'],'metrics':{k:{'mean_delta':v['delta']['mean'],'median_delta':v['delta']['median'],'sign_positive_zero_negative':v['sign'],'mean_relative_delta_pct':None if v.get('relative_delta_pct') is None else v['relative_delta_pct']['mean']}for k,v in m.items()},
                             'joint_counts':z['counts']}
out['p_logN']=out['p_comparison'].pop('logN')
out['p_logN']['SS_all_three_increase']=next(r for r in s['cells']if r['axis']=='logN'and r['polarity']=='p')['directions']['opposite']['counts']['SS_all_three_decrease']
for k in ('low_I_log','high_I_proxy_log','Ioff_log','load_proxy_log'):
    z=out['p_logN']['metrics'][k];z['geometric_mean_change_pct']=100*(10**z['mean_delta']-1);z['median_ratio_change_pct']=100*(10**z['median_delta']-1)
(HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
