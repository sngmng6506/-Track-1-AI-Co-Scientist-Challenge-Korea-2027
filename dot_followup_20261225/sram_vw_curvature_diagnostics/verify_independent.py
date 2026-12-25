"""Independent tape-contract and aggregate identity check; no model or MC evaluation."""
from pathlib import Path
import hashlib,json,sys,math
import numpy as np
HERE=Path(__file__).resolve().parent
KIT=next((HERE.parents[1]/'track1_in/extracted').iterdir())
sys.path.insert(0,str(KIT))
from mbcfet_kit.variation import L
NMC=2000
SEEDS=(271260,271261,271262,271263)
def expected_tape(seed):
    # Independently implement documented supplied generator order, not local_var or model.
    rng=np.random.default_rng(seed);h=hashlib.sha256()
    for r in range(5):
        for sigma in (L['Lg_nm'],L['Tsh_nm'],L['W_nm'],L['Tis_nm'],1.):
            z=np.asarray(rng.normal(0,sigma,NMC),dtype='<f8')
            h.update(np.ascontiguousarray(z).tobytes())
    return h.hexdigest()
def near(x,y,atol=1e-7):return math.isclose(x,y,rel_tol=0,abs_tol=atol)
def main():
    hashes={s:expected_tape(s) for s in SEEDS}
    old=json.loads((HERE.parent/'sram_width_nonlinear/PRIVATE_seed_cell_metrics.json').read_text())
    count=0
    for width,modes in old.items():
        for mode,tapes in modes.items():
            for s,rows in zip(SEEDS,tapes):
                for r in rows:
                    assert r['valid'] and r['tape_sha256']==hashes[s];count+=1
    assert count==120 and len(set(hashes.values()))==4
    print('PASS: expected four independent seed hashes agree with all',count,'prior width-trial records (same-law replay; not a new simulation)')
    target=HERE/'public_compact.json'
    if not target.exists():return
    d=json.loads(target.read_text());a=d['summary'];N=d['matched_draws']
    assert N==len(SEEDS)*NMC*5 and d['cell_tape_pairs']==20
    assert d['prior_nominal_FD_and_MC_parity_max_abs_mV_or_uA']==0
    assert abs(d['prior_component_var_delta_parity_abs_mV2'])<1e-10
    prev=json.loads((HERE.parent/'sram_mc_component_diagnostics/public_summary.json').read_text())['results']['full_geometry_residual']['summary']
    ref=prev['vw/paired_nonlinear_minus_linear_var_mV2']['mean']
    for prefix,names in (('variation_group',('geometry','zvt','interaction')),('role_group',('PG','PU','interaction'))):
        v=a[f'{prefix}/total_matched_extra_var_mV2']
        terms=[a[f'{prefix}/{name}/signed_extra_var_mV2'] for name in names]
        means=[a[f'{prefix}/{name}/signed_mean_mV'] for name in names]
        assert near(sum(terms),v) and near(v,ref)
        assert near(sum(means),a[f'{prefix}/total_residual_mean_mV'])
        largest=[d['largest_signed_term_counts'][f'{prefix}/{name}/largest_signed_term'] for name in names]
        assert all(0<=c<=20 for c in largest) and sum(largest)>=20 # exact ties may double count
        print(prefix,'extra variance',round(v,6),'signed shares (%)',
              [round(100*t/v,6) for t in terms],'mean shares mV',[round(m,6) for m in means],'largest',largest)
    assert near(a['variation_group/total_residual_mean_mV'],a['role_group/total_residual_mean_mV'])
    q=d['cross_diagnostic'];cross=d['operating_regime_cross_counts']['oper/any_r_crossings']
    assert 0<=cross<=N and near(q['r_crossed_any_role_pct'],100*cross/N)
    for k,c in d['operating_regime_cross_counts'].items():assert isinstance(c,int) and 0<=c<=N
    if 0<cross<N:
        u=q['r_crossed_any_role_conditional_RMSE_mV'];v=q['r_not_crossed_conditional_RMSE_mV']
        frac=100*cross*u*u/(cross*u*u+(N-cross)*v*v)
        assert near(frac,q['r_crossed_any_role_share_of_residual_square_pct'])
    exempt={'input_hashes','previous_metrics_sha256','previous_component_summary_sha256','lock_sha256','source_sha256'}
    # No model parameters or raw draw arrays in declared aggregate schema.
    expected={'scope','matched_draws','cell_tape_pairs','prior_nominal_FD_and_MC_parity_max_abs_mV_or_uA','prior_component_var_delta_parity_abs_mV2','summary','largest_signed_term_counts','operating_regime_cross_counts','cross_diagnostic'}
    assert set(d)-exempt==expected
    assert all(isinstance(v,(float,int)) and math.isfinite(v) for v in a.values())
    print('PASS independent aggregate additive identities, prior variance replay, crossing residual-square accounting, aggregate schema')
if __name__=='__main__':main()
