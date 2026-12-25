# Official-reference model-conditional integration, independent inversion in both directions

**Scope**: fixed documented `reference_device` with `reference_logic` work-function and widths (no geometry optimization, no candidate generation). Both full-data B_RBF and threshold-offset models use the same supplied nominal data and global variation law. The kit's note says the hidden scoring **Monte Carlo** reference was tuned to 3 nA p99; neither hidden scoring draws nor the population quantile is observed. This is a model-only comparison, not a true evaluator or evidence of actual circuit risk. No simulation calls outside the compact participant model.

Scramble seeds 271220–271227, fixed 4,096 Sobol Gaussian nodes with nested 1,024 prefixes. Common geometry perturbations; sample one polarity's work-function shift and integrate the other analytically. For target residual current y>0 and effective internal Vds w>0, solve monotone intrinsic overdrive t with
`I=K*t*w / ((0.06+0.25*t)^1.8+w^1.8)^(1/1.8)`, bounded by `y/K <= t <= y*(0.06+w)/(K*w-0.25*y)` when y<4Kw; otherwise unreachable. Invert softplus stably for dVt threshold and use its Gaussian CDF. Verify original `cond_batch` at first seed via extracted original source functions and dVt-after-threshold additive parity. P99 is numerical inversion of model probability exceeding 1%.

| Model | Integrated polarity | P(leak>3nA), mean (scramble range) | p99 nA mean (scramble range) |
|---|---|---:|---:|
| B_RBF | p | .716510% (.682888–.736546%) | 2.640364 (2.605088–2.691140) |
| B_RBF | n | .725847% (.697691–.745838%) | 2.645891 (2.629181–2.674734) |
| Offset | p | .719577% (.686163–.739521%) | 2.644649 (2.609390–2.695483) |
| Offset | n | .728866% (.700817–.748775%) | 2.650198 (2.633614–2.679335) |

All 16 direction-scramble values per model below 3 nA. Maximum same-seed directional difference over models is 0.01990 percentage points in raw risk or 0.02732 nA in p99, q4096. P-direction p99 cross-scramble range roughly .086 nA; n-direction .046 nA. The reference discrepancy is substantially larger than these numerical sensitivity diagnostics (~.35 nA, 11.7% relative to 3 nA). This is not an uncertainty interval or population bias estimate: the official anchor is an empirical hidden quantile. At first seed the independent inversion matches locked conditional P>3nA to absolute 3.04e-9 (B_RBF) and 3.15e-9 (offset); shifted CP additive parity exact. Nested 1,024 prefixes exhibit materially larger cross-scramble spreads, hence do not use a single coarse grid as a precise anchor comparison.

Nominal threshold-offset prediction gains have not closed this *model-only* reference discrepancy. Do not calibrate a complete circuit risk surface from one empirical reference point. Retain the fixed reference sensitivity as a diagnostic and require genuine independent target-evaluator data for calibration or candidate promotion.

**Reproduce** in the authorized starterkit workspace with `python track1_private/reference_reverse_cond/reference_reverse.py`. The script fits the same existing full models, requires existing local original conditional source, writes only per-seed aggregate summaries (no candidate coordinates, CP arrays, raw draws, model fitting parameters). `public_summary.json` excludes hardware-dependent elapsed time. This code does not use the actual hidden answer evaluator.
