"""Existing signed checkpoint nominal SRAM handoff audit on exact old five."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
B=HERE.parent
sys.path[:0]=[str(B/k) for k in ('task1_vt_offset','latent_kernel','delivery','sram_nonlinear_mc','sram_supported_pool')]
import offset_checkpoint_export as oc
import hybrid_checkpoint_export as hc
import nonlinear_mc as old
import offset_circuit_model as om, hybrid_circuit_model as hm
from mbcfet_kit.compact import CP_KEYS,sram_metrics

def forbid(*a,**k): raise AssertionError('No fit or training/test CSV read in nominal checkpoint handoff')
pd.read_csv=forbid
om.fit_model=forbid;hm.fit_model=forbid;old.fit_model=forbid
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stat(v):
    v=np.asarray(v,float);assert np.isfinite(v).all()
    return {'min':float(v.min()),'median':float(np.median(v)),'mean':float(v.mean()),'max':float(v.max())}
def main():
    x,A,chk=old.locked_inputs()
    assert x['geometry'].shape==(5,7) and x['widths'].shape==(5,5)
    checkpoints={'offset_RBF':oc.load(B/'task1_vt_offset'/'checkpoint_private'),
                 'B_RBF':hc.load(B/'latent_kernel'/'checkpoint_private')}
    assert checkpoints['offset_RBF'][1]['train_sha256']==checkpoints['B_RBF'][1]['train_sha256']
    # Retain verified preexisting kit-area coefficients and nominal no-var calls.
    assert all(a[0].kit_area==A['kit_area'] and a[0].avt==A['kit_area'] for a in checkpoints.values())
    roles={};outputs={}
    for name,(m,meta,_) in checkpoints.items():
        bundle=[]
        for i,t in enumerate(old.POL):
            design=dict(zip(old.DEV_KEYS,x['geometry'].T),W=x['widths'][:,i])
            cp=m(design,t)
            assert all(np.asarray(cp[k]).shape==(5,) and np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in CP_KEYS)
            assert (cp['Vt0']>1e-9).all() and (cp['Vt0']<2).all() and (cp['n']>1).all()
            bundle.append(cp)
        roles[name]=bundle
        ans=sram_metrics(*bundle)
        assert set(ans)=={'rm','wm','iread','vm','v0','vw'} and all(np.asarray(v).shape==(5,) and np.isfinite(v).all() for v in ans.values())
        assert (ans['iread']>0).all()
        outputs[name]=ans
    non_vt={k:max(float(np.max(abs(a[k]-b[k]))) for a,b in zip(roles['offset_RBF'],roles['B_RBF'])) for k in roles['offset_RBF'][0] if k!='Vt0'}
    bitwise_non_vt=all(np.array_equal(a[k],b[k]) for a,b in zip(roles['offset_RBF'],roles['B_RBF']) for k in non_vt)
    assert bitwise_non_vt and all(v==0 for v in non_vt.values())
    vtd=np.concatenate([1e3*(a['Vt0']-b['Vt0']) for a,b in zip(roles['offset_RBF'],roles['B_RBF'])])
    archived=json.loads((B/'sram_nonlinear_mc'/'decomposition_public.json').read_text())
    offset=outputs['offset_RBF']
    ref_n={k:stat(1e3*offset[k]) for k in ('rm','wm')}
    fd_parity={}
    for nm,attr in (('full_geometry_residual','full_fd_metrics'),('upper_marginal_nested_bc_p95_scenario','upper_fd_metrics')):
        r=np.asarray(x[attr][:,2],float);delta=float(1e6*np.max(abs(offset['iread']-r)))
        assert delta<=1e-10
        v={k:max(abs(ref_n[k][s]-archived['results'][nm][k]['nominal_mean_mV'][s]) for s in ref_n[k]) for k in ('rm','wm')}
        assert max(v.values())<=1e-9
        fd_parity[nm]={'five_nominal_Iread_bitwise':bool(np.array_equal(offset['iread'],r)), 'max_nominal_Iread_abs_uA':delta,
          'max_nominal_rm_stats_abs_mV':v['rm'],'max_nominal_wm_stats_abs_mV':v['wm']}
    fields={'rm':(1e3,'rm_mV'),'wm':(1e3,'wm_mV'),'iread':(1e6,'Iread_uA')}
    summaries={n:{name:stat(scale*v[k]) for k,(scale,name) in fields.items()} for n,v in outputs.items()}
    diff={}
    for k,(scale,name) in fields.items():
        z=scale*(outputs['offset_RBF'][k]-outputs['B_RBF'][k])
        diff[name]={**stat(z),'mean_abs':float(abs(z).mean())}
    data={'scope':'private fixed 5 exact original FD pass cells; immutable signed nominal checkpoint loads no CSV/refit/FD/MC; prior stochastic rejection and all guards unchanged, no candidate promotion',
        'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
        'fixed_count':5,'cells_per_origin':{'original':4,'combined1':1},
        'role_memberships':25,'both_arms':2,
        'checkpoint_validation':{'loaders_validated_source_and_arrays':True,'train_provenance_match':True,'no_input_CSV_reads':True,'kit_area_coefficients_unchanged':True},
        'prior_inputs_lock_verified':True,
        'all_non_Vt0_CP_bitwise_same_both_arms':bitwise_non_vt,
        'Vt0_role_difference_mV':{**stat(vtd),'mean_abs':float(abs(vtd).mean())},
        'offset_to_archived_nominal_parity':fd_parity,
        'nominal_metrics_summary':summaries,
        'offset_minus_B_RBF_nominal_metric_changes':diff,
        'area_and_candidate_set_unchanged':True,'FD_MC_replay_performed':False,'adoption':False}
    out=HERE/'aggregate.json';assert not out.exists()
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in data.items() if k!='nominal_metrics_summary'},indent=2))
if __name__=='__main__':main()
