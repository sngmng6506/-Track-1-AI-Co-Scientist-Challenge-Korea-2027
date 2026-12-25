import json
from pathlib import Path
p=Path(__file__).resolve().parent
a=json.load(open(p/'public_summary.json'))
o={k:v for k,v in a.items() if k!='groups'}
o['columns']=['polarity','knob','abs_leak_max_dec','direction','input_edges','near_leak_edges','disjoint_pairs','nuisance_L2_median','Vth0_shift_mV_median','low_gain_pct_median','load_delta_pct_median','logIoff_delta_median','logHighGate_delta_median','logIeff_delta_median','joint_sign_count','gate']
o['rows']=[]
def med(f):return None if f is None else f['median']
for p0,axes in a['groups'].items():
 for k,lim in axes.items():
  for l,g in lim.items():
   for direct,v in g['dirs'].items():
    o['rows'].append([p0,k,float(l),direct,g['input_edges'],g['observed_near_leak_edges'],g['disjoint_pairs'],med(g['nuisance_L2']),med(g['Vth0_delta_mV'])*(1 if direct=='forward' else -1) if g['Vth0_delta_mV'] else None,med(v['low_gain_pct']),med(v['load_delta_pct']),med(v['dlog']['leak']),med(v['dlog']['high']),med(v['dlog']['eff']),v['joint_sign_count'],v['practical_gate']])
(p/'public_compact.json').write_text(json.dumps(o,separators=(',',':'),allow_nan=False)+'\n')
