import json
from pathlib import Path
p=Path(__file__).resolve().parent
a=json.load(open(p/'public_summary.json'));o={k:v for k,v in a.items() if k!='per_pol'};o['columns']=['pol','group','count','model','metric','observed_mean','observed_median','MAE','p95_abs','MARE','p95_rel','signed_mean'];o['rows']=[]
for pol,groups in a['per_pol'].items():
 for group,g in groups.items():
  for model,v in g['models'].items():
   for met,z in v.items():
    ob=g['observed'][met];o['rows'].append([pol,group,g['rows'],model,met,round(ob['mean'],14),round(ob['median'],14),*[round(z[k],14) for k in ('MAE','p95_abs','MARE','p95_rel','signed_mean')]])
(p/'public_compact.json').write_text(json.dumps(o,separators=(',',':'),allow_nan=False)+'\n')
