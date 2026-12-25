"""Lossless selection of key aggregate fields for readable public size."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'public_summary.json').read_text())
out={k:v for k,v in d.items() if k!='results'}
out['derivative_columns']=['offset_mean','B_RBF_mean','cross_model_sign_agreement_count','offset_actual_endpoint_sign_agreement_count','B_RBF_actual_endpoint_sign_agreement_count','max_abs_chain_fd_difference']
out['projection_columns']=['small_endpoint_support_count','projected_legal_support_count','low_comb_gain_pct_mean','low_comb_gain_pct_max','high_comb_gain_pct_mean','high_comb_gain_pct_max','Ieff_comb_gain_pct_mean','Ieff_comb_gain_pct_max','CL_change_pct_mean','nominal_delay_change_pct_mean','nominal_delay_change_pct_min','both_low_positive_count','both_Ieff_positive_count','both_Ieff_gain_ge10pct_CL_nonincrease_count','same_spread_old_guard_count']
r={}
for axis,x in d['results'].items():
 v={k:a for k,a in x.items() if k in ('both_models_usable_count','both_models_legal_combined_endpoint_count','both_models_leak_stable_endpoint_count','per_model_usable_count','actual_combined_endpoint_max_abs_log_leak_drift_on_legal_both','compensating_Vth_volts_per_full_normalized_axis')}
 v['derivative']={k:[b['offset']['mean'] if b['offset'] else None,b['B_RBF']['mean'] if b['B_RBF'] else None,b['sign_agreement_both'],b['analytic_vs_combined_endpoint_sign_agreement_offset'],b['analytic_vs_combined_endpoint_sign_agreement_B_RBF'],b['max_abs_analytic_vs_combined_endpoint_derivative_diff']] for k,b in x['analytic_chain_log_derivative'].items()}
 for k in ('projected_minus','projected_plus'):
  v[k]={}
  for cl,g in x[k].items():
   take=lambda a,b:g[a][b] if g[a] is not None else None
   v[k][cl]=[g['two_model_small_endpoint_support_count'],g['projection_legal_support_count'],take('projected_both_low_comb_gain_pct','mean'),take('projected_both_low_comb_gain_pct','max'),take('projected_both_high_comb_gain_pct','mean'),take('projected_both_high_comb_gain_pct','max'),take('projected_both_Ieff_comb_gain_pct','mean'),take('projected_both_Ieff_comb_gain_pct','max'),take('projected_worst_CL_change_pct','mean'),take('projected_worst_nominal_delay_change_pct','mean'),take('projected_worst_nominal_delay_change_pct','min'),g['both_low_comb_positive_count'],g['both_Ieff_comb_positive_count'],g['both_Ieff_comb_gain_ge10pct_and_CL_nonincrease_count'],g['projected_old_speed_guard_if_log_SD_unchanged_count']]
 r[axis]=v
out['results']=r
def rounded(v):
 if isinstance(v,float):return float(f'{v:.8g}')
 if isinstance(v,list):return [rounded(x) for x in v]
 if isinstance(v,dict):return {k:rounded(x) for k,x in v.items()}
 return v
(p/'public_compact.json').write_text(json.dumps(rounded(out),separators=(',',':'),allow_nan=False)+'\n')
