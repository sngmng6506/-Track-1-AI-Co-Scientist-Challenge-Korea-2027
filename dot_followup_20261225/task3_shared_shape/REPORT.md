# Shared geometry-dependent residual AVT does not beat constant residual fit — HOLD

## Meaningful comparison
Prior R9 already reported a failed positive-residual ML approach (KEY_FINDINGS F08: physical 9.559/9.010% vs positive residual ML 9.610/9.028% MARE); exact old private implementation is unavailable. R21 extra logIon covariance residual also failed against the physical rank-one baseline. Rather than repeat broad regression, we test a single bounded common morphology adjustment that shares two slopes across polarities while preserving the exact baseline polarity-specific inverse-area weighted intercept. Distinct features are kit-box-normalized log(Tsh) and log(Lg/(W+Tsh)); physically motivated but not asserted necessary. The shift is regularized by fixed ridge .25 and slope bounds ±.2 to preserve positivity throughout the known input box. No feature search, model selection, clipping or tuning.

Same eight held folds, 80 groups of 40 supplied Vtsat observations per polarity; same nominal offset_RBF reconstruction excludes held IDs and matching geometries (1180 nominal rows). Cross-polarity exact MC-group geometries overlap 0. Per fold-index, the shared shape slopes use 60+60 complementary n/p group variances only; each polarity's constant residual AVT and geometry FD variance unchanged. Baseline constant reproduces all old holdout aggregate metrics exactly (max difference 0.0); bounded LS KKT residual <9e-18 and positive factor on every full-box corner (0.928–1.081 realized, held 0.954–1.062). No fit parameters in public aggregate.

## Held sample SD outcome
| Scope | constant MARE | shared shape MARE | constant RMSE (mV) | shared RMSE (mV) |
|---|---:|---:|---:|---:|
| overall | 9.29819% | 9.47139% | 3.04534 | 3.10000 |
| n | 9.49728% | 9.58982% | 2.91156 | 2.94216 |
| p | 9.09910% | 9.35296% | 3.17348 | 3.25018 |

Relative pooled MARE increase 1.86%, not the locked ≥5% improvement. Only n MARE within1% gate; 1/6 passes. Improvement for 65/160 groups, only 2/8 fold averages. Descriptive paired stratified group bootstrap, conditioning on existing CV predictions, mean difference +0.1732 percentage points with p2.5–p97.5 [+0.0690,+0.2805] pp; not an independent CV inferential or population confidence interval. Nominal 90% coverage 90.0469→90.0781%, 99% coverage 98.7813→98.7656%; 90/99% quantile pinball and centered variance score are slightly worse, not improved. Local variance predictions remain positive and bounded. These are reused synthetic simulator marginal-device samples, each sample SD based on just 40 draws, not true physical AVT or SRAM joint variance inference.

**Decision: retain constant geometry-residual AVT + geometry FD; reject the fixed shared geometry correction.** This does not exclude other geometry dependencies, nor establish zero hidden regret/score. No different feature or penalty tuned from the held results, no adoption or circuit evaluations. Publication contribution is careful comparison and negative result, not novel mismatch physics.

Source shared_shape.py, LOCK.md, INPUT_LOCK.sha256; compact_summary.py emits aggregate-only public_summary.json. Requires authorized kit and previous nominal helper/aggregate. No raw sample, row identities, fitted intercept/slopes or model artifacts released.

Verification: entire independently repeated aggregate and compact re-emission byte-identical.
