from pathlib import Path
import json
H=Path(__file__).resolve().parent
X=json.loads((H/'aggregate.json').read_text())
def R(m,n=3):return f"{m['min']:.{n}f}–{m['max']:.{n}f}"
def yes(v):return 'PASS' if v else 'HOLD'
res=['# Fixed shared-Vth p99 headroom ladder: model-only risk/speed trade-off','',
'2026-12-26 KST. All prior geometries and widths unchanged, no claim of calibration/score/candidate adoption. One frozen priority geometry and one archived supported class-B fixed shortlist minimax helper p99 delay geometry, selected from OLD archived data before fresh outcomes. Archived selected family support and minimax exactly verified. Exactly the old Task1 B_RBF and offset_RBF checkpoint-only loaders, statistical fit and raw CSV reads blocked. Fitted parameter state and input source/checkpoint hashes unchanged. Old full-refit versus loaded checkpoint nominal metric parity is known, but some compact-field bitwise differences from matrix layout remain; this work does not claim historical MC byte identity.',
'',f"Fixed pilot q2048 (seed {X['pilot_seed']}), five shared n/p/both-model Vth0 roots, 17-point legal-domain grid, 16 bisections, ordered root/strict numerical bracket. New q8192 2 scrambles and four supplied-helper independent model seeds with 2,000 draws each (same tape across models, arms and references), {X['mc_helper_calls']} calls and {X['mc_modeled_memberships']:,} modeled memberships, not independent physical data. QMC cached fast vs original finite stencil max abs discrepancy {X['qmc_original_solver_max_abs_probability_difference']:.3g}, zero guard flips. Cap-root precision {X['fresh_quantile_cap_precision_nA']:.3g} nA is only numerical interval width, not integration or physical/model uncertainty.",
'',f"Unchanged reference modeled MC p99 leak {R(X['reference']['mc_p99_leak_nA'])} nA, p99 helper delay {R(X['reference']['mc_p99_delay_ps'])} ps. The hidden simulation reference is not observed here; model-relative speed improvement not official realized speed.",
'','## All fixed results','',
'| Existing geometry | target nA | QMC p99 upper range nA | helper p99 leak range nA | helper p99 delay range ps | own ref delay reduction (% range) | raw+speed old support all8 | hypothetical underestimation F2 raw all8 | strict old QMC stress+speed+support |',
'|---|---:|---:|---:|---:|---:|---|---|---|']
for geo,g in X['geometries'].items():
    for a in ('anchor',)+tuple(map(str,X['targets_nA'])):
        d=g['arms'][a]
        if d['status']!='OK':
            res.append(f"| {geo} | {a} | — | — | — | — | HOLD | HOLD | HOLD |");continue
        q=d['qmc'];m=d['mc']
        res.append(f"| {geo} | {a} | {R(q['p99_upper_nA'])} | {R(m['p99_leak_nA'])} | {R(m['p99_delay_ps'])} | {R(m['reference_relative_speed_reduction_pct'],2)} | {yes(m['raw_speed_support_all'])} | {yes(m['caps']['factor_underestimate']['all_pass'])} | {yes(q['caps']['stress']['all_cap_and_speed_and_support'])} |")
res+=['','The old stronger stress criterion is conditional modeled P(L>3nA/1.35) ≤0.1090908%; it is not the official raw p99 metric. The old guard additionally requires class-specific 13-node FD speed and support. Fresh supplied-helper empirical stress counts are retained separately and are not a substitute for conditional QMC. All results are interpreted under frozen model law; QMC numerical stability and additional MC seeds cannot detect model bias.','','## Hypothetical factors and acceptance boundaries','',f"Whole-leak multiplier F1=(1.13)(1.08)={X['hypothetical_factors'][0]:.6f}, effective raw cap {X['hypothetical_adjusted_caps_nA'][0]:.6f} nA; F2=1/(.87×.92)={X['hypothetical_factors'][1]:.6f}, effective cap {X['hypothetical_adjusted_caps_nA'][1]:.6f} nA. These scenarios are not inferred correction factors or safety guarantees, and keep speed unchanged only by hypothetical definition. The target 2.55 nA deliberately exceeds both scenario caps. The target 2.4 nA nearly coincides with F2 adjusted cap (no meaningful margin). Fresh empirical percentile at a root can differ from pilot target; no re-rooting or target reselection. Both models are related, paired seeds not independent evidence across models.",
'','| Geometry/target | QMC target pass /4 | helper raw /8 | helper F1 /8 | helper F2 /8 | helper stress diagnostic /8 | helper old speed /8 | old support | strict QMC stress /4 all |',
'|---|---:|---:|---:|---:|---:|---:|---|---|']
for geo,g in X['geometries'].items():
    for a in ('anchor',)+tuple(map(str,X['targets_nA'])):
        d=g['arms'][a]
        if d['status']!='OK':
            res.append(f"| {geo}/{a} | HOLD | — | — | — | — | — | — | — |");continue
        m=d['mc'];q=d['qmc'];z=m['caps']
        res.append(f"| {geo}/{a} | {q.get('target_pass_memberships','—')} | {z['raw']['pass_memberships']} | {z['factor_plus']['pass_memberships']} | {z['factor_underestimate']['pass_memberships']} | {z['stress']['pass_memberships']} | {m['speed_pass_memberships']} | {yes(d['old_support_pass'])} | {yes(q['caps']['stress']['all_cap_pass'])} |")
res+=['','All nominal design process and width bounds unchanged, same certified support class, no width/footprint/area optimization. MC geometry-box exits and support are model-domain diagnostics, not failure rates. No official hidden score or independent physical observation. Preserve original frozen designs and old strict guard; no selection or promotion from these scenario arms. Private pilot root Vth records and input-selection receipt are not public. Only source/aggregate/results table can be shared after scope review.']
(H/'REPORT.md').write_text('\n'.join(res)+'\n')
