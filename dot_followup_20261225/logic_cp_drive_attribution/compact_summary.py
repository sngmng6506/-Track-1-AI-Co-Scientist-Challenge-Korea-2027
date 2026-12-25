"""Project full aggregate to compact public means/counts, no model rerun."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def main():
    d=json.loads((HERE/'public_summary.json').read_text())
    r={k:v for k,v in d.items() if k!='models'}
    r['compact_schema']={'phi_groups':['Vt0','slope_DIBL','K_Rs'],'grouped_phi':['electrostatics','drive'],
        'restore_gain_bias_order':['low_gate_full_drain','high_gate_half_drain','off'],
        'restore_gain_polarity_order':['n','p'],'restore_count_order':['both_low_gate_ge_ref','both_low_gate_ge_ref_and_nominal_le_raw_cap',
        'both_low_gate_ge_ref_and_nominal_le_stress_cap','nominal_over_raw_cap','nominal_over_stress_cap']}
    models={}
    for model,classes in d['models'].items():
        models[model]={}
        for cl,z in classes.items():
            out={k:v for k,v in z.items() if k not in ('bias_attribution','restoration_diagnostic_only')}
            out['bias_attribution']={}
            for pol,bs in z['bias_attribution'].items():
                out['bias_attribution'][pol]={}
                for bias,v in bs.items():
                    out['bias_attribution'][pol][bias]={'ratio_mean':v['candidate_to_reference_current_ratio']['mean'],
                    'mean_100ln_current_ratio':v['mean_100ln_current_ratio'],'phi_100ln':list(v['mean_100ln_shapley'].values()),
                    'grouped_phi_100ln':list(v['mean_100ln_grouped_shapley'].values()),
                    'intrinsic_100ln':v['mean_100ln_intrinsic_current_ratio'],'series_attenuation_100ln':v['mean_100ln_series_attenuation_ratio']}
            out['restoration_diagnostic_only']={}
            for name,v in z['restoration_diagnostic_only'].items():
                out['restoration_diagnostic_only'][name]={'bias_gain_by_polarity':[[v['mean_I_variant_over_candidate_by_polarity_bias'][p][b] for b in r['compact_schema']['restore_gain_bias_order']] for p in 'np'],
                'nominal_leak_ratio_to_candidate':v['mean_INV_nominal_off_ratio_to_candidate'],
                'nominal_leak_ratio_to_reference':v['mean_INV_nominal_off_ratio_to_reference'],
                'counts': [v[k] for k in ('both_low_gate_currents_at_least_reference','both_low_gate_currents_at_least_reference_and_nominal_leak_le_raw_cap',
                    'both_low_gate_currents_at_least_reference_and_nominal_leak_le_stress_cap','nominal_leak_over_raw_cap','nominal_leak_over_stress_cap')]}
            models[model][cl]=out
    r['models']=models
    payload=json.dumps(r,separators=(',',':'),allow_nan=False)+'\n'
    assert len(payload.encode())<20000
    (HERE/'public_compact.json').write_text(payload)
    print('PUBLIC_COMPACT_BYTES',len(payload.encode()))
if __name__=='__main__':main()
