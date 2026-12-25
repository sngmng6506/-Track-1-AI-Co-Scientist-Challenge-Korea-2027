# Direct total Task3 SD baselines — STOP

The physical nominal-derivative plus residual Pelgrom variance model is compared against a direct total Vtsat variance predictor trained exclusively on existing MC group labels. This is a falsification of replacing the nominal predictor for Task3, not a new variation law. Historical area-only LS was already tested and is reproduced as a comparator; a scalar moment-optimal area calibration, free log-area exponent and shape-sensitive log-variance residual are fixed alternatives, not novel regression methodology.

## Locked test
Same 160 original group designs, 80 per polarity, 40 supplied local Vtsat samples per design, and exact four hash folds per polarity (60 fit, 20 held). Unique group IDs and exact geometry disjointness enforced; held variance labels are set to NaN before fitting. No nominal CP or training curves loaded, no hidden data, no new MC, no parameter tuning. Total variance fit is positive (all 640 held predictions finite and positive), and may NOT be added to geometry variance as residual AVT. Models: historical areaLS; area-moment (a=mean(A·S²)); free log-area variance power via OLS and train-only proper-score scale; fixed inverse-area with direct log residual in four standardized relative-geometry-noise factors (Ridge alpha=10) plus same train-only scale. The archive area-LS per-fold MARE and RMSE are exactly reproduced, max pooled/polarity difference 0.0; older rounded MARE/RMSE/proper-score archive also agrees within 0.51e−6. The stronger B_RBF physical geometry-residual reference is archived on the identical folds, not newly fit here. Sample-centered coverage uses observed held group mean, so it is purely descriptive and not a deployable predictive interval.

| Model | n MARE (%) | p MARE (%) | pooled MARE (%) | pooled RMSE (mV) | Proper variance score (nats) |
|---|---:|---:|---:|---:|---:|
| Historical area LS | 10.2383 | 9.7334 | 9.985826 | 3.201244 | −3.110294 |
| Area proper-moment | 10.3125 | 9.6580 | 9.985237 | 3.195317 | −3.110308 |
| Free log-area power | 10.6788 | 9.6855 | 10.182141 | 3.296737 | −3.109488 |
| Shape offset Ridge | 10.0917 | 10.6184 | 10.355049 | 3.395444 | −3.108707 |
| Archived B_RBF physical geometry residual | 9.4591 | 9.1128 | 9.285974 | 3.044917 | not available in this archive |

The area proper moment's pooled MARE improves only 0.000589 percentage points relative to area LS, and the shape/log-area alternatives are worse. All four (including conventional area comparator) meet **0/8** prelocked practical checks: ≥5% pooled MARE reduction vs B_RBF, pooled RMSE nonincrease, n/p separate MARE/RMSE noninferiority and ≥0.02 nats proper-score improvement vs same-fold area LS per polarity. Proper-score improvements vs area-LS or older cubic physical LS archives are negligible or negative and do not establish comparison to stronger B_RBF score. Sample-centered coverage90 ~90.53–90.63% and coverage99 ~98.88–98.94% are descriptive, with no distribution/yield guarantee. The direct fitted variance must not be interpreted as residual mismatch variance or transferred to SRAM/logic. Stop this alternative family, retain archived geometry-residual head; fresh independent groups or known perturbations are necessary for stronger real progress. No latent population-sigma floor, hidden score or submission claim.

A fresh-process rerun matched aggregate bytes exactly. Release only source, locks and aggregate (no coefficients, predictions, raw labels, group IDs or supplied geometry). No push.
