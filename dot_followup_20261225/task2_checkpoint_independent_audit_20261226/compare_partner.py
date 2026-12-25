"""Compare separately computed checkpoint-only diagnostics; no training/model use."""
from pathlib import Path
import json,pandas as pd,numpy as np
A=Path(__file__).resolve().parent
B=A.parent/'checkpoint_only_task2_delivery_20261226'
d=json.loads((A/'aggregate.json').read_text())
for k in d['arms']:
 a=pd.read_csv(A/f'PRIVATE_{k}_TASK2_CHECKPOINT_NOT_SUBMISSION.csv',float_precision='round_trip')
 b=pd.read_csv(B/f'TASK2_{k}_PRIVATE_CHECKPOINT_ONLY_DIAGNOSTIC_NOT_SUBMISSION.csv',float_precision='round_trip')
 assert a.columns.tolist()==b.columns.tolist() and a[['rank','knob']].equals(b[['rank','knob']])
 diff=float(np.abs(a.iloc[:,2:].to_numpy()-b.iloc[:,2:].to_numpy()).max())
 r1={q['knob']:q for q in json.loads((A/f'PRIVATE_{k}_ROOTS.json').read_text())}
 r2={q['knob']:q for q in json.loads((B/f'TASK2_{k}_PRIVATE_CHECKPOINT_ONLY_CHECKS.json').read_text())['rows']}
 assert set(r1)==set(r2)
 re=max(abs(r1[q]['root']-r2[q]['root'])for q in r1)
 assert diff<1e-8 and re<1e-12
 d['arms'][k]['partner_checkpoint_max_abs_field_pp']=diff
 d['arms'][k]['partner_checkpoint_max_abs_root_V']=re
 d['arms'][k]['partner_checkpoint_exact_rank_and_labels']=True
(A/'aggregate_with_parity.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
