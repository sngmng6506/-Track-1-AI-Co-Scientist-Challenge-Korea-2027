"""Public fold aggregate counts, qualified outcome stats, qualified per-definition summaries."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'public_summary.json').read_text())
o={k:v for k,v in r.items() if k not in ('input_matching','outcomes')}
o['support']=r['input_matching']['support']
fields=('definition','fold','eligible_inputs','pre_SS_matching_pairs','ss_gap_eligible_pairs','disjoint_pairs','qualified','distinct_bins_selected','pair_sha256')
o['match_columns']=['polarity']+list(fields);o['match_rows']=[]
o['outcome_columns']=['polarity','definition','fold','target','pairs','SS_gap_rounded_median_mV_dec','abs_match_log_gap_rounded_medians','signed_match_log_gap_means','raw_logI_mean','raw_logI_median','raw_logI_p05','raw_logI_p95','normalized_log_rise_mean','normalized_log_rise_median','normalized_log_rise_p05','normalized_log_rise_p95','positive_count','negative_count','zero_count','gap_vs_normalized_difference_spearman']
o['outcome_rows']=[]
o['qualified_cell_summary']={}
for pol,vs in r['input_matching']['cells'].items():
    out=r['outcomes'][pol]
    for k,z in vs.items():
        o['match_rows'].append([pol]+[z[f]for f in fields])
        if k in out:
            a=out[k]
            for target,w in a['target'].items():
                o['outcome_rows'].append([pol,z['definition'],z['fold'],target,a['disjoint_pairs'],z['SS_gap_mV_dec_rounded_median'],z['abs_match_log_gap_rounded_medians'],a['signed_match_log_gap_means']]+[w[f][s]for f in ('raw_low_minus_high_SS_logI_difference','normalized_low_minus_high_SS_log_rise_difference')for s in ('mean','median','p05','p95')]+[w[f]for f in ('positive_count','negative_count','zero_count','gap_vs_normalized_difference_spearman')])
    o['qualified_cell_summary'][pol]={}
    for d in ('supplied_SS','low_vd_curve_SS'):
        q=[v for k,v in out.items()if k.startswith(d)];n=sum(x['disjoint_pairs']for x in q)
        o['qualified_cell_summary'][pol][d]={'qualified_folds':len(q),'qualified_pairs':n}
        if n:
            o['qualified_cell_summary'][pol][d]['outcome']={}
            for target in ('logId_vd0.65_vg0.10','logId_vd0.65_vg0.20'):
                v={'positive':sum(x['target'][target]['positive_count']for x in q),'negative':sum(x['target'][target]['negative_count']for x in q),
                    'mean_normalized_difference':sum(x['target'][target]['normalized_low_minus_high_SS_log_rise_difference']['mean']*x['disjoint_pairs']for x in q)/n}
                o['qualified_cell_summary'][pol][d]['outcome'][target]=v
o['replay_identical_bytes']=(p/'first_aggregate.json').read_bytes()==(p/'public_summary.json').read_bytes() and 'REPLAY_IDENTICAL'in(p/'replay.log').read_text()
(p/'public_compact.json').write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
