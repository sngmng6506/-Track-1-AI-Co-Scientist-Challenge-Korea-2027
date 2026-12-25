"""Public-safe margins and calibration aggregates; no learned coefficients or individual groups."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'aggregate.json').read_text())
o={k:v for k,v in r.items() if k!='folds'}
o['folds']=[{k:v for k,v in row.items() if not k.endswith('_min') and not k.endswith('_max')} for row in r['folds']]
o['predicted_relative_variance_factor_held_range']=[min(row['held_factor_min'] for row in r['folds']),max(row['held_factor_max'] for row in r['folds'])]
o['predicted_relative_variance_factor_box_range']=[min(row['box_corner_factor_min'] for row in r['folds']),max(row['box_corner_factor_max'] for row in r['folds'])]
o['replay_identical_bytes']=(p/'first_aggregate.json').exists() and (p/'first_aggregate.json').read_bytes()==(p/'aggregate.json').read_bytes() and 'REPLAY_IDENTICAL' in (p/'replay.log').read_text()
(p/'public_summary.json').write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
