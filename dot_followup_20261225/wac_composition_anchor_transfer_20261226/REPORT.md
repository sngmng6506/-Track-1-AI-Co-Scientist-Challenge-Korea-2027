# WAC held transfer of geometry-informed nominal composition — verified gain and strict HOLD

**Decision: do not activate composition head for WAC or change any candidate.** Strong observed Ion accuracy improvement is real in the supplied synthetic nominal WAC table and scientifically useful, but precommitted stronger no-regression and comparator gates failed. No additional transfer/model tuning, no depth optimizer or R4 replacement. Exact R4 archive and independent actual FO3/depth scorer remain unavailable.

## Frozen experiment
Executed the previous pre-output LOCK exactly. Original Task1 offset_RBF checkpoint loaded (no nominal carrier refit); compare A existing fixed shares vs B geometry-specific quadratic ALR share allocation trained once on the provided nominal TRAIN labels only per polarity and triplet (α=1, fixed head.py, no WAC labels or depth as share head input). Same frozen nominal totals and other CP. Refit the exact existing WAC restricted componentwise log-depth residual separately for each arm on the same 640 TRAIN WAC points of each fixed low/high/old hash/random_new held cell (160 held, 8 cells/1280 memberships). Existing zero-depth anchor, Vt0/dibl/n/K frozen, α=.1 and 27 features unchanged. Nominal geometry/ID vs WAC intersections zero per polarity; no train/held overlap in WAC. Inputs-only masks hashed before label parsing; train labels read by row subset, held labels first read after private held predictions saved for that cell; no held output tuning. All private inputs unchanged. Models and held masks reused development data, not independent sealed data. All 8 legacy offset/B comparison and direct CP controls, plus depth4 archived direct cubic/RBF endpoints, reproduce exactly (max absolute discrepancy 0); direct endpoint controls also evaluated on same fixed hash4.

B's immutable nominal Rs/Cside bitwise preserved; all 3,200 aggregate reconstruction memberships (2 triplets × 800 WAC input geometries × 2 polarities) also bitwise re-sum to original totals. All nonsplit nominal coordinates exact, zero-depth decoded relative equality within 4.11e−15. WAC support: nominal empirical box exit n10/p8 of 800 and nearest-neighbor training q90 exceed n71/p86; retain every row. Unequal component log multipliers in both triplets on all 1280 held memberships; actual post-depth totals differ on all 1280 despite identical anchor totals, maximum absolute relative difference Rs6.76%, Cside10.75%. No arbitrary share adjustment or clipping. Positivity, existing threshold guard and zero correction at depth0 all pass.

## Observed and secondary held metrics (equal-cell mean)
| Outcome | depth4 A | depth4 B | Relative gain | hash4 A | hash4 B | Relative gain |
|---|---:|---:|---:|---:|---:|---:|
| Observed Ion MARE (%) | .183873 | .109549 | 40.42% | .247543 | .051329 | 79.26% |
| Observed Ioff log10 MAE (decades) | .000266871 | .000265756 | .42% | .000257088 | .000258429 | −.52% |
| Reported noisy Rs MARE (%) | 1.327471 | 1.127464 | 15.07% | 1.541868 | 1.017040 | 34.04% |
| Reported noisy Cside MARE (%) | 1.304733 | .971370 | 25.55% | 1.467624 | .834595 | 43.13% |
| Reported noisy Cint MARE (%) | 1.314054 | 1.314054 | 0 | 1.176105 | 1.176105 | 0 |
| Noisy CP Ieff proxy MARE (%) | 1.089124 | 1.069042 | 1.84% | 1.106483 | 1.069113 | 3.38% |
| Single-polarity CP delay proxy MARE (%) | 1.376929 | 1.278524 | 7.15% | 1.412026 | 1.243899 | 11.91% |

Relative gain =1−B/A; negative means degradation. Ion MARE improves all eight individually (23.63–84.06% relative), n/p depth means 39.79/40.79% relative reduction. But observed Ioff log MAE worsens in 5/8 cells (largest relative deterioration 2.42%), and leakage p95 absolute log / optimistic errors violate 8 of 24 total endpoint-tail checks. All Ion p95 gates pass. These small absolute leakage differences still fail the precommitted no-worsening gate; we did not redefine tolerance. Reported extraction-noisy CP labels and proxy delay are not independent paired n/p FO3 observations.

## Strong held comparator check
| Direct held endpoint metric | depth4 direct_CP | depth4 cubic | depth4 RBF | depth4 B | hash4 direct_CP | hash4 cubic | hash4 RBF | hash4 B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ion MARE (%) | 1.458419 | .082361 | .075288 | .109549 | .869148 | .057082 | .047036 | .051329 |
| Ioff log MAE (decades) | .042204 | .006538 | .004790 | .000266 | .027142 | .003984 | .002718 | .000258 |

Direct endpoint models lack coherent physical CP/FO3 output. B has substantially better observed leakage error than the direct controls, but RBF retains better Ion label accuracy on both depth4/hash4. Both facts matter. No general label estimator superiority.

## Gate conclusions (prelocked)
- G0 invariants and prior control parity: PASS; all 1280 held memberships in each triplet have unequal depth multipliers.
- G1 transfer endpoint test: all four ≥5% Ion improvement groups pass, but cell endpoint means only 11/16 and tails 16/24 meet nonincrease. **FAIL.**
- G2 legacy + secondary safeguards: 56/56 and 40/40 PASS.
- G3 strongest direct comparator: equal-group checks 9/12, per-cell 42/48. **FAIL.**

The share-head's downstream effect is therefore a clear model-and-label-level result, not merely explanatory: when reused upstream of this specific componentwise WAC transform, changing only nominal composition changes post-depth totals and significantly improves held supplied Ion accuracy. But it does not satisfy our leakage safety and comparator requirements; active WAC replacement is unjustified. Actual Task6 optimum, physical causal effect and regret remain unidentified (one observed depth per geometry; no independent exact paired n/p matched-depth evaluation). Existing R4 and all guards remain unchanged.

Private frozen held arrays retained for independent mechanism accounting; no raw rows, per-design predictions, coordinates, or fitted CP/weights should be published. Share-safe code/lock/aggregate evidence only. No repeated run or new candidate generated.

## Independent corroboration
Separately calculated A/B held endpoint and seven-metric aggregate comparison: 288 numeric fields, 264 exact, maximum absolute difference 3.80e−16 (tolerance 1e−13). See independent_AB_parity.json. Independent strong-baseline audit rescored the primary frozen direct predictions without refit; 388 primary score fields and 144 historical fields agree, max primary/historical CP/historical endpoint absolute discrepancies 0.0, legacy endpoint-equivalence residual 6.94e−18. Independent G3 counts 9/12 and 42/48 match primary, all mask/input hashes and source context files unchanged. This is independent arithmetic/prediction implementation corroboration, not new independent physical data, so no additional score/real-world claim.
