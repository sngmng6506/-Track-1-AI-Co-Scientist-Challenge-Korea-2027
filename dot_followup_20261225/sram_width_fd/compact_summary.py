"""Emit compact tabular aggregate only; no row-level experiment information."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'aggregate.json').read_text())
o={k:v for k,v in r.items() if k!='results'}
fields=['matched','nominal_both_polarities_q90_supported_control','nominal_both_polarities_q90_supported_arm','strict_control','strict_arm','strict_new','strict_lost','raw_control','raw_arm','gain3_balanced_rm6_iread_nonloss','rm6_nonloss','wm6_nonloss','iread_nonloss','balanced_margin_delta_mV','nominal_iread_delta_uA','analytic_geometry_box_exit_control_pct','analytic_geometry_box_exit_arm_pct','analytic_box_exit_delta_pp']
metric_fields=['nominal_delta_mV','sd_delta_mV','m6_delta_mV','p_role_zvt_variance_delta_mV2','n_role_zvt_variance_delta_mV2','geometry_variance_delta_mV2']
o['columns']=['mode','PU_increment_nm','geometry_arm']+fields+[(m+'_'+k) for m in ('rm','wm') for k in metric_fields]
def pack(v):return round(v['mean'],10) if isinstance(v,dict) else v
o['rows']=[[m,int(d),g]+[pack(a[k]) for k in fields]+[pack(a['metrics'][m0][k]) for m0 in ('rm','wm') for k in metric_fields] for m,vs in r['results'].items() for d,by in vs.items() for g,a in by.items()]
o['replay_identical_bytes']=(p/'first_aggregate.json').exists() and (p/'first_aggregate.json').read_bytes()==(p/'aggregate.json').read_bytes() and 'REPLAY_IDENTICAL' in (p/'replay.log').read_text()
(p/'public_summary.json').write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
