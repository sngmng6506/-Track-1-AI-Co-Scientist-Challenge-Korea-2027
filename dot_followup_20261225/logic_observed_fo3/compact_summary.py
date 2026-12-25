"""Aggregate-only compact report."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'aggregate.json').read_text())
o={k:v for k,v in r.items() if k!='folds'}
o['fold_columns']=['fold','pairs','both_legal','arm','tpd_MARE','tpd_p95_rel','leak_abs_log_MAE','legal_rank_tau','cap_nA','actual_feasible','pred_feasible','false_eligible','missed_eligible','picks','oracle_picks','unsafe_picks','shortage','overlap','top1_valid_regret','top5_all_valid_regret','actual_feasible_Kendall']
o['fold_rows']=[]
for i,f in enumerate(r['folds']):
    for name,v in f['models'].items():
        b=v['same_grid']
        for cap,s in v['selection'].items():
            fields=('actual_feasible','pred_feasible','false_eligible','missed_eligible','picks','oracle_picks','unsafe_picks','shortage','overlap','top1_valid_regret','top5_all_valid_regret','actual_feasible_kendall_tau')
            o['fold_rows'].append([i,f['pairs'],f['both_legal'],name,b['tpd']['MARE'],b['tpd']['p95_relative'],b['leak_log_abs']['mean'],b['legal_kendall_tau'],int(cap)]+[s[k] for k in fields])
o['replay_identical_bytes']=(p/'first_aggregate.json').exists() and (p/'first_aggregate.json').read_bytes()==(p/'aggregate.json').read_bytes() and 'REPLAY_IDENTICAL' in (p/'replay.log').read_text()
(p/'public_summary.json').write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
