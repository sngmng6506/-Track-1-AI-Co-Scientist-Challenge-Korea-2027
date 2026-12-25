# R26 — K-only prediction does not improve observable current
The prospective development plan was pushed at 43a82bcfbe391a5b25a88e459bd335dc1fb5af02 before real fits. R25 observed thickness dependence motivated a compact K residual with fixed perimeter exponent 1, logLg/logTsh/logN modifiers. This is an empirical model specialization, not a new transport law. Four reused R23 development views, identical 25%-budget samples and full-budget descriptive samples, same hybrid curve-recovered or raw training target within each matched comparison. The R8 full physical anchor refit matched archived predictions exactly. All non-K CPs and Cgg held fixed, no clipping, no new MC/hidden labels/candidates.

| 25% primary view | R8 K logMAE | compact K logMAE | K improvement | R8 I–V normalized error | compact I–V | I–V improvement |
|---|---:|---:|---:|---:|---:|---:|
| R7 joint n | .049458 | .003867 | 92.18% | 2.413544 | 2.534732 | -5.02% |
| R7 joint p | .033513 | .003807 | 88.64% | 1.385880 | 1.409846 | -1.73% |
| R13 lower n | .004507 | .004534 | -0.60% | .092891 | .107234 | -15.44% |
| R13 lower p | .003849 | .004573 | -18.81% | .138066 | .144879 | -4.93% |

Broad Ridge matches compact across all four primary cells (compact/broad recovered K errors .995, .973, 1.026, 1.015). All four I–V vs R8 fail 5% improvement. Ioff lower-n compact .067897 vs R8 .064211 (ratio1.0574) fails no-harm. Existing n<1 anchor violations cause 42 repeated method/design/seed rows in R7 n (6 design-seed cases across 7 methods), zero added. All 16 blocks complete, 57,204 held design-method rows, no omissions; 14,301 full-budget descriptive rows. Full-budget R8 is better than compact in both K and I–V across all four cells. Raw target heads also show no practical rescue; no target substitution for primary claim.

## Interpretation
Under the supplied evaluator the positive-current implicit equation I=K g(Vg−I Rs,Vd−2I Rs) has log-K sensitivity 1/[1+I Rs(∂u ln g+2∂w ln g)] in the monotone positive regime. Thus K sensitivity can contract at high currents, while near off-state current the effect approaches one-to-one. A lower K error alone does not guarantee lower terminal I–V error when other extracted parameters are imperfect or compensating. This is an equation-level explanation and observed empirical discrepancy, not a causal diagnosis of individual CP errors. The model is synthetic supplied data, not measured silicon or official hidden performance. R25's physical association remains useful, but isolated K replacement is rejected. F42 high leverage and common physical anchor failures motivate testing lower complexity jointly across observable CPs; no new proof of label efficiency or circuit gain. Existing R11/R19 options unchanged.

Independent audit reproduced 57,204 held rows and rederived all 2,400 supplied curve-recovered K labels. 96 Ridge normal-equation checks max 1.143e-12, prediction relative error max 1.998e-15; 336 group summaries, 36 numeric gates (29 pass, 7 fail), all matched. All physical anchor and frozen candidate hashes unchanged.

Detailed local protocol, metrics, and audit: round26_shared/PLAN.md, round26_{r7_n,r7_p,lower_n,lower_p}/manifest.json and metrics.csv; round26_audit/REPORT.md. 
