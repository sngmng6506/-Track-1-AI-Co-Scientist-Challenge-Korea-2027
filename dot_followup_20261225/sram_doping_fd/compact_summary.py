"""Aggregate-only compact tabulation, no row-level data."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'aggregate.json').read_text())
o={k:v for k,v in r.items() if k!='results'}
fields=['matched','nn_control','nn_arm','strict_control','strict_arm','strict_new','strict_lost','strict_arm_supported','raw_control','raw_arm','gain3_balanced_rm6_iread_nonloss','strict_and_gain3','rm6_nonloss','wm6_nonloss','iread_nonloss','vw_lower','pg_to_pu_log_current_ratio_gain_at_control_vw','pg_Rs_log_ratio','pu_Rs_log_ratio','balanced_margin_delta_mV','iread_delta_uA','box_exit_control_pct','minus2_cov_vm_vw_delta_mV2']
mfields=[(m,k) for m in ('rm','wm','vm','vw') for k in ('nominal_delta_mV','fd_sd_delta_mV','variance_delta_mV2')+ (('m6_delta_mV',) if m in ('rm','wm') else ())]
o['columns']=['mode','logN_increment','geometry_arm']+fields+[m+'_'+k for m,k in mfields]
def pack(v):return round(v['mean'],10) if isinstance(v,dict) else v
o['rows']=[[m,float(d),g]+[pack(a[k]) for k in fields]+[pack(a['metrics'][m0][k]) for m0,k in mfields] for m,vs in r['results'].items() for d,by in vs.items() for g,a in by.items()]
o['replay_identical_bytes']=(p/'first_aggregate.json').exists() and (p/'first_aggregate.json').read_bytes()==(p/'aggregate.json').read_bytes() and 'REPLAY_IDENTICAL' in (p/'replay.log').read_text()
(p/'public_summary.json').write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
