# Task1 held bias error budget and unavailable-oracle diagnosis
Exactly the archived 10 held views, 2,137 memberships / 1,544 distinct polarity-designs; B and B_RBF metric replay fingerprint **0**. Supplied observed curves only. The objective is the archived normalized composite error (the three curve families averaged and scaled by .1 decade/.1 relative error), not hidden official score. The same 56 informative points; two Vd=0 IdVd points excluded from the relative loss. This is reused TRAIN development evidence.

| Bias family | B MAE | B_RBF MAE | B_RBF fraction of normalized composite |
|---|---:|---:|---:|
| IdVg at Vd=.05 V (decade) | .002186 | .001635 | 20.45% |
| IdVg at Vd=.65 V (decade) | .002249 | .001671 | 20.90% |
| IdVd at Vg=.325 V (relative) | .4548% | .3276% | 40.98% |
| IdVd at Vg=.65 V (relative) | .07325% | .05976% | 7.48% |
| Cgg (relative) | .05045% | .04073% | 10.19% |

Half-gate IdVd alone contributes roughly 41% of the remaining composite despite only seven bias points, since the official family weighting normalizes for its count. All five largest per-point contributions are Vg=.325 V, Vd=.186–.557 V; equal-view MAE .327–.338%, pooled p95 1.62–1.68%, equal-view signed mean +.18–.19%. The two log-IdVg groups contribute a further ~41% combined. Priority is therefore near-threshold current fidelity, not high-gate current or capacitance.

## Mechanism diagnosis
The known held observed curves and Vtlin/Vtsat/SS permit the existing frozen extraction algorithm to recover the compatible seven compact totals with near-zero curve reconstruction residual (equal-view normalized composite .00001862; worst view recovery composite .00002348). These **unavailable held oracles are not deployable predictors or independent physical truth**; replacements can compensate or interact and are not additive attribution. Every substitution below completed all 10 views with physical curve validity. Unchanged other CP coordinates are verified. When preserving leakage, Vt0 is re-inverted to the original *predicted* Ioff, never true Ioff.

| B_RBF oracle substitution | Normalized composite | Change vs B_RBF .0133243 |
|---|---:|---:|
| recovered Vt0 only | .00161882 | 87.85% lower |
| recovered Rs preserving predicted Ioff | .01297351 | 2.63% lower |
| recovered Cside only | .01310918 | 1.61% lower |
| recovered K preserving predicted Ioff | .01331609 | .061% lower |
| recovered DIBL preserving predicted Ioff | .01333624 | .090% worse |
| recovered n-1 preserving predicted Ioff | .01334313 | .142% worse |
| recovered Cint only | .01332427 | essentially unchanged |
| all recovered compact totals | .00001862 | diagnostic numerical floor only |

Threshold coordinate remains dominant: both B and B_RBF have equal six non-Vt0 CPs, and replacing Vt0 alone gives identical score .00161882. The recovered Vt0 log-coordinate MAE falls .003170→.002559 under RBF; other CP log errors are far smaller aside from Rs (~.000833). Current leakage-anchor accuracy transfers to threshold-current and Cgg while physical regeneration avoids inconsistencies. A separate new head for many other CPs is unlikely to recover meaningful loss by itself. Prioritize residual-leakage/threshold fidelity under pre-fixed held splits; do not claim R11 or hidden-score wins or circuit-tail safety.
