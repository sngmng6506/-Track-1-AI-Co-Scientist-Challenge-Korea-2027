"""Aggregate-only post-lock descriptive check; no model evaluation."""
from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent
D=json.loads((P/'PRIVATE_HOLDOUT.json').read_text())
T=json.loads((P/'PRIVATE_PILOT.json').read_text())
S=json.loads((P/'public_summary.json').read_text())
R=np.array([r['metric'] for r in D['records']]).reshape(len(D['uni']),3,4,3)
assert R.shape==(10,3,4,3) and all(r['valid'] for r in D['records'])
pi=[D['modes'].index(x) for x in ('full_geometry_residual','upper_marginal_nested_bc_p95_scenario')]
z=R[:,pi].min(1)
pp=np.array([r['worst_metrics'] for r in D['uni']])
raw=np.array([r['raw'] for r in D['uni']])
thr=np.array([0,0,30])
assert np.array_equal(raw,(pp>=thr).all(1))
pr=(z>=thr).all(-1)
tapes=np.array([r['tape'] for r in D['records']]).reshape(10,3,4)
assert (tapes==tapes[0,0][None,None]).all() and len(set(tapes[0,0]))==4
for a,I in D['inds'].items():
    assert len(I)==5 and len(set(I))==5
    for i,j in zip(T['sel'][a],I):
        assert T['rows'][a][i]==D['uni'][j]
    assert pr[I].sum(0).tolist()==S['holdout']['policies'][a]['raw_preferred_by_tape']
def summary(q):
    n=len(q);assert n
    Q=np.array(q); delta=z[Q]-pp[Q,None]
    return {'candidates':n,'holdout_candidate_tape_memberships':n*4,
            'pilot_both_mode_raw_count':int(raw[Q].sum()),
            'fresh_both_mode_raw_memberships':int(pr[Q].sum()),
            'fresh_component_failures_by_mode':(R[Q]<thr).sum((0,2)).tolist(),
            'fresh_both_mode_component_failures':(z[Q]<thr).sum((0,1)).tolist(),
            'pilot_worst_two_mode_mean':pp[Q].mean(0).tolist(),
            'fresh_worst_two_mode_mean':z[Q].mean((0,1)).tolist(),
            'fresh_minus_pilot_mean':delta.mean((0,1)).tolist(),
            'fresh_minus_pilot_mean_absolute_difference':abs(delta).mean((0,1)).tolist(),
            'fresh_minus_pilot_negative_counts':(delta<0).sum((0,1)).tolist()}
out={'scope':'Post-lock descriptive comparison on exact locked candidates, 256 common pilot and 2,000 fresh tapes, changing tape and sample count confounded; no inference of cause',
     'metric_units':['mV','mV','uA'],'component_order':['RM6','WM6','median_Iread'],'mode_order':D['modes'],
     'all_selected_candidates_by_arm':{a:summary(I) for a,I in D['inds'].items()},
     'pooled_four_pilot_feasible_candidates':summary(np.flatnonzero(raw).tolist()),
     'pilot_feasible_counts_by_arm':{a:int(raw[I].sum()) for a,I in D['inds'].items()},
     'pilot_feasible_candidates_still_preferred_raw_any_fresh_tape_by_arm':{a:int((pr[I].any(1)&raw[I]).sum()) for a,I in D['inds'].items()},
     'private_candidate_rows_published':False,'new_MC':0}
print(json.dumps(out,indent=2,allow_nan=False))
