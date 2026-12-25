# Task3 nonlinear conditional variance propagation — HOLD
The input-work-function offset carrier previously had the strongest nominal curve match, but no meaningful local sigma gain. This controlled check changes only how the **same** Vtsat head is propagated through the kit's independent Gaussian Lg, Tsh, W and Tis variability, not the distribution or nominal model.

Same 8 held-group folds (each 60 train groups, 20 held, 1180 nominal fit rows excluding held geometry), 6,400 supplied Vtsat observations; same frozen scalar threshold-offset and log-dibl heads recovered from the identical Vtlin/Vtsat quantities; no observed held value used in fitting or tuning. On perturbed geometry G, Vtsat = μ(G) + zvt AVT/sqrt(A(G)). For independent zvt, Var(Vtsat)=Var_G μ(G)+AVT² E_G[1/A(G)]. This conditional finite-tape variance calculation integrates zvt analytically and estimates only geometric moments with two independent 1,024-node scrambled Sobol tapes (512 prefixes for convergence), 1,310,720 modeled geometry memberships across all train and held folds. Same sampled variation law; no clipping/selection or new simulator observations. The unbounded Gaussian has nonzero probability of invalid log-feature inputs, and inverse-area moments near zero need not be finite even if conditioning only on positivity. Thus the identity requires a lawful finite-moment domain; reported values are finite valid-tape moments, not an exact unbounded-population variance guarantee. Model nominal Vt0 positivity, upper bound, dibl, log-feature and finite area checks pass. No other output is estimated or claimed.

The exact prior FD fold AVT fingerprints agree within 6.67e-16 mV·µm; prior pooled held SD MARE within 3.47e-16 and RMSE 1.20e-14 mV. Fitting the scalar AVT on complementary groups only, each of the two moment representations is compared with existing sample variance.

| Estimator | Pooled held sample-SD MARE | RMSE (mV) | Variance log score (lower is better) |
|---|---:|---:|---:|
| Original FD | 9.298187% | 3.045339 | −6.223024411 |
| QMC tape 1 | 9.295626% | 3.045669 | −6.223016256 |
| QMC tape 2 | 9.295659% | 3.045643 | −6.223016704 |
| QMC pooled 1024 each | 9.295633% | 3.045656 | −6.223016480 |
| QMC pooled 512 each | 9.293983% | 3.045575 | −6.223017731 |

The numerical MARE spread against pooled 1024 is ≤0.001651 percentage points (passes 0.05 pp tolerance). The pooled 1024 gain is **0.002554 percentage points** (0.0275% relative) while RMSE and variance log score slightly deteriorate. All QMC alternatives fail both pooled superiority criteria (4/6 conditions each); neither polarity violates the 1% noninferiority tolerances. A more exact nonlinear model-based propagation is not practically useful for this scored marginal observable, unlike SRAM nonlinear circuitry where FD failed materially. This is not a statement that a hypothetical independent physical evaluation would show the same result, nor that the unknown official sigma target uses the 40-draw sample SD.

Reject this additional computational burden for current Task3 selection; preserve the frozen geometry-residual baseline and previous guards. Public source, lock and aggregate only; exact fitted coefficients and inputs/outputs remain private.
