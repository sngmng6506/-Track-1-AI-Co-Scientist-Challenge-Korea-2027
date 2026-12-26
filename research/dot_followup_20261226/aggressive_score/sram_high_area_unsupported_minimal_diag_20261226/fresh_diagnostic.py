"""Safe arithmetic recount of selected unsupported fresh arm; no evaluations."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
l=json.loads((H/'PRIVATE_FOUR_ARM_LOCK.json').read_text());p=json.loads((H/'PRIVATE_FRESH_POLICY_LOCK.json').read_text());r=json.loads((H/'PRIVATE_fresh_panels.json').read_text())
selected=[i for i in p['exploratory_ids']if not l['rows'][i]['nominal_support']];assert len(selected)==1
k=selected[0];rows=[z for z in r if z['slot']==k];assert len(rows)==8 and all(z['valid']for z in rows)
v=np.array([z['metrics']for z in rows]);assert np.isfinite(v).all()
a=l['rows'][k];out=dict(direction=a['direction'],fraction=a['fraction'],area_saving_pct=100*a['saving'],nominal_support=False,
    fresh_worst_joint_margin_mV=float(v[:,:2].min()),fresh_worst_read_slack_uA=float(v[:,2].min()-30),fresh_mean_modeled_box_exit_pct=float(np.mean([z['box_exit']/2000*100 for z in rows])),new_model_calls=0,adopted=False)
(H/'fresh_selected_diagnostic_public_safe.json').write_text(json.dumps(out,allow_nan=False,indent=2));print(json.dumps(out,allow_nan=False))
