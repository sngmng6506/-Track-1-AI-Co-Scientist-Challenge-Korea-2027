# Fixed nominal-device OOF support-dependent joint endpoint error envelope (2026-12-26)

**Decision: 4/5 prelocked checks pass; practical gate fails on mean width.** The support-conditioned diagnostic catches more far-support adverse observed residuals, but it is not uniformly sharper. Do not use it to alter guard, predictors, candidate set, or selection. Not a repeated simulation/optimization, and not an actual error bound or guarantee.

## What was evaluated

Use the previous exact archived five-fold endpoint handoff, 1200 n +1200 p distinct TRAIN device rows (960 training/240 held per fold, each row held once). Verify 14 source input hashes, row handoff manifest, original input-based fold order, exact observed endpoints, unique IDs and geometries. No model fitting or new simulation. Fit only input scaling on each 960 training rows; derive train-LOO nearest distance q50/q90; map matched fold's held row to low/medium/high based on its nearest train neighbor. Same 8D feature transform as previous input-support audits. Verify distance calculations and assignments independently with exact KDTree. This differs from previous B_RBF support taper/model selector and global signed leakage calibration screen; no output model changes or candidate-level calibration here.

Joint adverse log10 score per row is maximum of zero, (true−pred logIoff), log10(pred/true raw low-gate Id and raw full-gate Id), and log10(true/pred Cgg endpoint). A joint margin m corresponds to a common adverse factor 10^m on these four **nominal device endpoint values only**. Cgg endpoint is not exact circuit load; raw Id endpoints are not full circuit switching behavior or an observed joint circuit outcome. Report both fixed B_RBF and primary offset_RBF.

For each polarity/model and evaluation fold, compute one global 95% one-sided order-statistic envelope or three fixed support bins from OOF residual records of the other four folds (evaluation residual excluded in both). Calibration count floor 30; minimum high-bin calibration counts 101 n and 83 p, no fallback. Evaluate envelopes on the same held fold. Independent scalar order-statistic and miss count verification; repeat whole static result byte-identical. Because the historical OOF models are trained on overlapping TRAIN data, and labels and models were reused across historical development, this is retrospective cross-verification, **not a new untouched validation, exchangeable conformal guarantee or true safety model**. No uncertainty transfer to actual candidate geometry/variation-law draws.

## Measured nominal joint adverse residuals by support

| Polarity/model | Joint error p95 low | medium | high | Spearman with distance/q90 |
|---|---:|---:|---:|---:|
| n offset_RBF | .000565446 | .000865157 | .001306758 | .1506 |
| p offset_RBF | .000507988 | .000785524 | .001315571 | .1880 |
| n B_RBF | .003199459 | .004033583 | .006250151 | .1205 |
| p B_RBF | .003419829 | .004428925 | .005334298 | .1781 |

All scores log10 units, not percentage points. Offset high/low p95 ratio 2.31× n and 2.59× p; high-bin p95 greater than low in all ten original polarity/fold cells, but weak rank association indicates high distance does not imply high error pointwise. High bins contain 133 n and 110 p held rows; low 589/613 and middle 478/477. Primary high-bin endpoint p95 for n/p respectively: Ioff optimism .00130676/.00131557; low-gate current optimism .00034581/.00040403; full-gate current optimism .00024488/.00026377; Cgg underestimate .00005204/.00004722. Joint nominal high-bin p95 is ~1.003014/1.003034 multiplicative, not a measured actual circuit risk factor. It cannot be compared as if equivalent to the earlier F1/F2 hypothesized circuit leakage multipliers.

## Retrospective cross-verified 95% envelope comparison

Counts denote misses (J>margin), not actual false-safe selections. Width is mean common log10 margin over original 1200 held rows of each polarity.

| Polarity/model | Whole misses global → support | High bin misses | Low bin misses | Mean margin global → support |
|---|---:|---:|---:|---:|
| n offset_RBF | 59→57 | 18→5 /133 | 13→28 /589 | .000781220→.000799470 |
| p offset_RBF | 62→60 | 17→5 /110 | 13→31 /613 | .000699215→.000714101 |
| n B_RBF | 60→61 | 13→8 /133 | 21→28 /589 | .003991593→.004034685 |
| p B_RBF | 60→57 | 10→4 /110 | 25→29 /613 | .004278233→.004428366 |

Offset high-bin miss fraction 35/243 (14.40%)→10/243 (4.12%), low-bin 26/1202 (2.16%)→59/1202 (4.91%), all 121/2400→117/2400. Mean width +2.34% n, +2.13% p, while average multiplicative factor n 1.00180045→1.00184271, p 1.00161130→1.00164581. Coverage redistributes to match support but width is slightly higher; gate demanded both polarity all-row misses AND mean width nonincrease plus high-bin nonincrease and pooled ≥2 fewer and zero sparse fallback. Only width fails, so no use/re-tuning. B_RBF comparator also not a general support-envelope improvement. Descriptive counts, no inferential p-values because cross-fit dependence and historical selection.

## Existing fixed portfolio input-only support mapping

Read prior exact private exports and validate manifest/digests. Use full 1200 TRAIN input scaler and LOO NN q50/q90 per polarity; this differs in training size from held-fold calibration and is **input-only mapping** (do not assign any residual estimate/bound to these candidates). Task4 role widths Wn,Wp; Task5 n_PD,n_PG,p_PU. No new candidates or prediction metrics read for this check.

| Existing policy | Roles | Low | Medium | High |
|---|---|---:|---:|---:|
| H4j same-shape priority ladder | n | 0 | 0 | 5 |
| H4j | p | 1 | 4 | 0 |
| H4k geometry-diverse five | n | 3 | 0 | 2 |
| H4k | p | 3 | 2 | 0 |
| H4 mixed | n | 2 | 0 | 3 |
| H4 mixed | p | 3 | 2 | 0 |
| H5h reserve five | n PD | 3 | 2 | 0 |
| H5h | n PG | 2 | 3 | 0 |
| H5h | p PU | 2 | 3 | 0 |

The nominal observed high-distance residual inflation in both polarities is a practical caution when weighing the all-high n-role ladder vs a geometry-diverse alternative. Existing H5h reserve roles are supported nominally on this diagnostic. This is *neither* a reason to change candidates *nor* an extrapolation guarantee: all ladder geometries may still be accurate and no actual circuit tail label was added; process shifts can leave nominal support, shared draws and full curve errors are not covered. Earlier priority local matched nominal support is still insufficient. No actual risk or optimum claim, no new simulation, no fit of predictive models, no official score, no adoption. Keep old strict HOLD, R11/R19/R4 and all frozen artifacts unchanged. STOP repeated support bins/threshold tuning.

## Reproduction

With approved kit and existing private archive present at original project-relative paths, run `python audit.py` to reproduce `aggregate.json` (same-process environment); independent repeated run matched bytes. Source confirms input hashes internally but does not emit them. Output is share-safe aggregate counts, fold/bin summaries, margins and guard statuses; never include raw rows, private manifests, exact geometry, IDs, weights, or per-row errors.
