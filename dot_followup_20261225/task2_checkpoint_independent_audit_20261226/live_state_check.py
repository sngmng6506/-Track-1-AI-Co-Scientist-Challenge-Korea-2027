"""No-fit loaded-model state checks before/after the already fixed root arithmetic only."""
from pathlib import Path
import json,hashlib
import numpy as np
import checkpoint_audit as a
import account_sameleak as calc
HERE=Path(__file__).resolve().parent
def state(m,k):
    arrays=a.model_arrays(m)
    for p in 'np':
        if k=='B_RBF':
            for n,v in zip(['x','ell','sol'],m.kernel_m[p]):arrays[f'{p}_extra_{n}']=np.asarray(v,dtype=np.float64)
        if k=='offset_RBF':
            sc,rd,x,ell,sol=m.offset_m[p]
            for n,v in [('x',x),('ell',ell),('sol',sol)]+[(x,getattr(sc,x+'_'))for x in ['mean','scale','var']]+[(x,getattr(rd,x+'_'))for x in ['coef','intercept']]:
                arrays[f'{p}_extra_{n}']=np.asarray(v,dtype=np.float64)
    return (a.bck.canonical_digest(arrays),json.dumps(m.avt,sort_keys=True),m.avt_mode)
def cpfingerprint(m,d):
    z={}
    for pol in 'np':
        cp=m(d,pol)
        for k,v in cp.items():z[f'{pol}_{k}']=np.asarray(v,dtype=np.float64)
    return a.bck.canonical_digest(z)
out={}
for k in ('B','B_RBF','offset_RBF'):
    m,p=a.get(k)
    ref=dict(calc.S['reference_device'],W=20.);s0=state(m,k);c0=cpfingerprint(m,ref)
    chk={c['knob']:c for c in json.loads((HERE/f'PRIVATE_{k}_ROOTS.json').read_text())}
    for step in calc.S['knob_steps']:
        d=dict(ref);d[step['knob']]+=step['step']
        # Exactly the locked nominal raw and root points, not another optimization.
        d1=dict(d,Vth0=chk[step['knob']]['root'])
        calc.components(m,d);calc.components(m,d1)
    assert s0==state(m,k) and c0==cpfingerprint(m,ref)
    out[k]=dict(live_all_learned_array_plus_AVT_digest_unchanged=True,live_reference_CP_digest_unchanged=True,number_of_prelocked_step_raw_and_root_points=14)
assert a.fit_calls==a.blocked_reads==0 and a.poly_calls==6
d=dict(scope='Separate checkpoint-only live state check around 14 original nominal raw/root points per model; no new roots or refits.',models=out,guard_counts={'fit':a.fit_calls,'read':a.blocked_reads,'dummy_basis':a.poly_calls},source_sha256=a.sha(Path(__file__)))
(HERE/'live_state_aggregate.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(json.dumps(d,indent=2))
