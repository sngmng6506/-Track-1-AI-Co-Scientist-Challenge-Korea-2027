# Fixed shared-Vth p99 headroom ladder: model-only risk/speed trade-off

2026-12-26 KST. All prior geometries and widths unchanged, no claim of calibration/score/candidate adoption. One frozen priority geometry and one archived supported class-B fixed shortlist minimax helper p99 delay geometry, selected from OLD archived data before fresh outcomes. Archived selected family support and minimax exactly verified. Exactly the old Task1 B_RBF and offset_RBF checkpoint-only loaders, statistical fit and raw CSV reads blocked. Fitted parameter state and input source/checkpoint hashes unchanged. Old full-refit versus loaded checkpoint nominal metric parity is known, but some compact-field bitwise differences from matrix layout remain; this work does not claim historical MC byte identity.

Fixed pilot q2048 (seed 271301), five shared n/p/both-model Vth0 roots, 17-point legal-domain grid, 16 bisections, ordered root/strict numerical bracket. New q8192 2 scrambles and four supplied-helper independent model seeds with 2,000 draws each (same tape across models, arms and references), 104 calls and 208,000 modeled memberships, not independent physical data. QMC cached fast vs original finite stencil max abs discrepancy 3.47e-18, zero guard flips. Cap-root precision 1.79e-06 nA is only numerical interval width, not integration or physical/model uncertainty.

Unchanged reference modeled MC p99 leak 2.309–2.825 nA, p99 helper delay 7.758–7.869 ps. The hidden simulation reference is not observed here; model-relative speed improvement not official realized speed.

## All fixed results

| Existing geometry | target nA | QMC p99 upper range nA | helper p99 leak range nA | helper p99 delay range ps | own ref delay reduction (% range) | raw+speed old support all8 | hypothetical underestimation F2 raw all8 | strict old QMC stress+speed+support |
|---|---:|---:|---:|---:|---:|---|---|---|
| conservative | anchor | 0.938–0.951 | 0.794–1.015 | 7.467–7.552 | 3.75–4.59 | HOLD | PASS | HOLD |
| conservative | 2.05 | 2.058–2.086 | 1.749–2.234 | 6.819–6.895 | 12.10–12.97 | HOLD | PASS | HOLD |
| conservative | 2.2 | 2.209–2.239 | 1.878–2.400 | 6.763–6.838 | 12.82–13.69 | PASS | PASS | HOLD |
| conservative | 2.3 | 2.310–2.341 | 1.964–2.511 | 6.728–6.803 | 13.28–14.15 | PASS | HOLD | HOLD |
| conservative | 2.4 | 2.410–2.443 | 2.050–2.622 | 6.694–6.769 | 13.71–14.58 | PASS | HOLD | HOLD |
| conservative | 2.55 | 2.561–2.596 | 2.179–2.788 | 6.647–6.721 | 14.32–15.19 | PASS | HOLD | HOLD |
| priority | anchor | 2.065–2.093 | 1.770–2.253 | 6.493–6.578 | 16.17–17.04 | PASS | PASS | HOLD |
| priority | 2.05 | 2.063–2.092 | 1.768–2.251 | 6.493–6.578 | 16.16–17.04 | PASS | PASS | HOLD |
| priority | 2.2 | 2.215–2.245 | 1.899–2.416 | 6.439–6.523 | 16.86–17.72 | PASS | HOLD | HOLD |
| priority | 2.3 | 2.315–2.347 | 1.986–2.527 | 6.406–6.489 | 17.29–18.14 | PASS | HOLD | HOLD |
| priority | 2.4 | 2.416–2.449 | 2.073–2.637 | 6.374–6.456 | 17.71–18.55 | PASS | HOLD | HOLD |
| priority | 2.55 | 2.568–2.602 | 2.204–2.802 | 6.328–6.410 | 18.29–19.13 | PASS | HOLD | HOLD |

The old stronger stress criterion is conditional modeled P(L>3nA/1.35) ≤0.1090908%; it is not the official raw p99 metric. The old guard additionally requires class-specific 13-node FD speed and support. Fresh supplied-helper empirical stress counts are retained separately and are not a substitute for conditional QMC. All results are interpreted under frozen model law; QMC numerical stability and additional MC seeds cannot detect model bias.

## Hypothetical factors and acceptance boundaries

Whole-leak multiplier F1=(1.13)(1.08)=1.220400, effective raw cap 2.458210 nA; F2=1/(.87×.92)=1.249375, effective cap 2.401200 nA. These scenarios are not inferred correction factors or safety guarantees, and keep speed unchanged only by hypothetical definition. The target 2.55 nA deliberately exceeds both scenario caps. The target 2.4 nA nearly coincides with F2 adjusted cap (no meaningful margin). Fresh empirical percentile at a root can differ from pilot target; no re-rooting or target reselection. Both models are related, paired seeds not independent evidence across models.

| Geometry/target | QMC target pass /4 | helper raw /8 | helper F1 /8 | helper F2 /8 | helper stress diagnostic /8 | helper old speed /8 | old support | strict QMC stress /4 all |
|---|---:|---:|---:|---:|---:|---:|---|---|
| conservative/anchor | — | 8 | 8 | 8 | 8 | 0 | PASS | PASS |
| conservative/2.05 | 0 | 8 | 8 | 8 | 0 | 6 | PASS | HOLD |
| conservative/2.2 | 0 | 8 | 8 | 8 | 0 | 8 | PASS | HOLD |
| conservative/2.3 | 0 | 8 | 6 | 6 | 0 | 8 | PASS | HOLD |
| conservative/2.4 | 0 | 8 | 4 | 2 | 0 | 8 | PASS | HOLD |
| conservative/2.55 | 0 | 8 | 2 | 2 | 0 | 8 | PASS | HOLD |
| priority/anchor | — | 8 | 8 | 8 | 0 | 8 | PASS | HOLD |
| priority/2.05 | 0 | 8 | 8 | 8 | 0 | 8 | PASS | HOLD |
| priority/2.2 | 0 | 8 | 8 | 6 | 0 | 8 | PASS | HOLD |
| priority/2.3 | 0 | 8 | 6 | 6 | 0 | 8 | PASS | HOLD |
| priority/2.4 | 0 | 8 | 4 | 2 | 0 | 8 | PASS | HOLD |
| priority/2.55 | 0 | 8 | 2 | 2 | 0 | 8 | PASS | HOLD |

All nominal design process and width bounds unchanged, same certified support class, no width/footprint/area optimization. MC geometry-box exits and support are model-domain diagnostics, not failure rates. No official hidden score or independent physical observation. Preserve original frozen designs and old strict guard; no selection or promotion from these scenario arms. Private pilot root Vth records and input-selection receipt are not public. Only source/aggregate/results table can be shared after scope review.

## Practical conclusion and exact replay record

- Priority 2.05 is practically unchanged relative to existing anchor (worst helper delay 6.5781 versus 6.5775 ps), and both hypothetical factors pass all 8 model-seed memberships. Relaxing the modeled target to 2.20, 2.30, 2.40, 2.55 gives worst helper delays 6.5234, 6.4891, 6.4563, 6.4099 ps, but F2 passes only 6/8, 6/8, 2/8, 2/8; respectively F1 passes 8/8, 6/8, 4/8, 2/8. Every raw empirical p99 + class speed/support passes all 8; no strict guard.
- Stronger-supported conservative (old geometry box-exit diagnostic 31.60% vs priority 71.57%) 2.20 arm had maximum helper p99 leak 2.400303565 nA, helper p99 delay 6.838414244 ps, min paired own-reference speed gain 12.8248% and min paired old-anchor gain 9.4322%. It passes raw, F1, F2 and class B speed all 8, and both-carrier FD proxy worst 6.849140308 ps. But F2 effective cap 2.4012 nA gives only .000896435 nA headroom and FD speed cap 6.85 ps gives .000859692 ps headroom. Old conditional stress worst 1.02123% vs 0.1090908% (9.36× target): HOLD, not acceptance. More aggressive 2.30–2.55 arms preserve raw speed but lose factor robustness. Original conservative anchor remains strict-risk pass but old speed fail. No adoption.
- All 10 interior roots verified but every fresh target p99 upper estimate exceeds its own pilot target on some tape. This is an empirical check of root-selection instability, not a probability bound. A hypothetical exact p99 target of 2.4 nA cannot be treated as realized stable cap or calibrated uncertainty.
- The initial computation completed all 12 arms but final JSON serialization failed because of a NumPy Boolean. Initial source and first log preserved with SHA lock, no numerical or model/seed/roots changed. Exact previously frozen root receipt was replayed without new pilot; persistence added per-arm summary files and scalar encoding. All 12 first-vs-final raw+speed / strict gate log lines match exactly. An intermediate replay was interrupted before any arm output to add these private incremental receipts. The 104 planned model helper calls are the unique tape-arm memberships; repeated computation is not extra independent evidence. No private geometry, model weights, exact thresholds, or raw draw arrays in public_safe.json.
