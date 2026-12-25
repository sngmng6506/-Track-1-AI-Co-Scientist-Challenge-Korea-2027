"""Redact small-cell precision beyond rounded aggregate nuisance scale."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'public_summary.json').read_text())
for a in r['input_lock'].values():
    for k in ('Vth0_step_mV','nuisance_L2','nuisance_Linf','nuisance_to_target_normalized_displacement'):
        if k in a:
            z=a.pop(k)
            a[k+'_rounded_median']=round(z['median'],1 if k=='Vth0_step_mV' else 2)
r['replay_identical_bytes']=(p/'first_aggregate.json').read_bytes()==(p/'public_summary.json').read_bytes() and 'REPLAY_IDENTICAL' in (p/'replay.log').read_text()
(p/'public_compact.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
