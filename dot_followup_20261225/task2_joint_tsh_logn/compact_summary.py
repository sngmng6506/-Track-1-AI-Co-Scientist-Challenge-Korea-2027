"""Aggregate only, small support-cell geometry statistics rounded."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'public_summary.json').read_text())
for z in r['input_match'].values():
    for k in ('Tsh_decrease_nm','logN_increase','Vth0_abs_diff_mV','nuisance_L2','nuisance_Linf','nuisance_to_joint_target_displacement'):
        if k in z:z[k+'_rounded_median']=round(z.pop(k)['median'],1 if k=='Vth0_abs_diff_mV'else 2)
r['replay_identical_bytes']=(p/'first_aggregate.json').read_bytes()==(p/'public_summary.json').read_bytes() and 'REPLAY_IDENTICAL'in(p/'replay.log').read_text()
(p/'public_compact.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
