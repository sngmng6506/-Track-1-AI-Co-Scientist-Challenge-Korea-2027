# Fixed PG-only intermediate area study — primary-model raw margin discovery, no adoption

## Locked setting
Exactly five original 2.5%-saving controls. Only access transistor PG width changed using the supplied footprint equation for four prespecified intermediate savings (1.5%, 1.75%, 2.0%, 2.25%) together with fixed 1.25% and 2.5% anchors. Geometry and all other transistor widths unchanged, no fitting or adaptive width search. Frozen offset checkpoint loaded and verified; all 30 arm-control rows nominally legal and all-role q90 NN-supported. Same four NEW prespecified seed tapes of 2,000 draws in each of three prior AVT modes. All 360 calls / 720,000 modeled draws finite and valid, 58.18s observed wall on four process workers. Same-seed tape digests match across cells, widths and modes; opposing inverter trip voltage vm invariant bitwise whenever changing PG; max mean write-margin/vw balance discrepancy 1.735e-18 V. These are simulator/model-conditional checks of disjoint local perturbations, not new measured outcomes, true yields or scorer truth.

The full geometry-residual AVT and simultaneous marginal nested-bootstrap p95 stress are the primary model/stress hypotheses because held marginal-device SD comparisons previously favored residual fitting. The p95 scenario is not a joint confidence interval. Naive area-only AVT with separately modeled geometry is retained explicitly as sensitivity, not tuned or discarded. Raw circuit gates 0mV / 0mV / median 30uA; old strict circuit gates 8mV / 8mV / median 31uA; old strict area admission additionally >=2.5%, support and all three modes/all twelve tapes. Model-only primary raw diagnostic does not change admission.

## Results (counts of five cells passing every one of four fresh tapes in indicated modes)

| Area saving | Residual raw all4 | p95 stress raw all4 | Both primary raw all8 | Both primary strict circuit all8 | Naive raw all4 | All3 raw all12 |
|---:|---:|---:|---:|---:|---:|---:|
| 1.25% anchor | 5 | 5 | 5 | 2 | 0 | 0 |
| 1.50% | 5 | 5 | 5 | 0 | 0 | 0 |
| 1.75% | 5 | 4 | 4 | 0 | 0 | 0 |
| 2.00% | 5 | 2 | 2 | 0 | 0 | 0 |
| 2.25% | 3 | 0 | 0 | 0 | 0 | 0 |
| 2.50% anchor | 1 | 0 | 0 | 0 | 0 | 0 |

All rows are nominally supported. The 2.00% intermediate has 20/20 full-residual raw seed-cell passes and 10/20 adverse seed-cell passes; under adverse p95 WM6 spans -4.014 to +4.419mV across all 20 observations. Full-residual WM6 spans +2.430 to +9.425mV. No naive raw passes on ANY level/tape/cell and zero all-twelve strict or raw cases. At 2.25%, only 3/20 adverse raw passes and zero adverse all-four cells. Compared with historical 1.25% anchor, fresh upper-mode strict all-four count 2, previously zero: raw primary conclusion is more stable than strict at that anchor, and seed variability remains relevant.

The paired mean changes versus 2.5% (mV, primary full residual / stress) are:
|Saving| ΔWM6 | ΔRM6 | Δmedian Iread (uA) |
|---|---:|---:|---:|
| 1.50% | +11.805 / +12.070 | -2.738 / -2.739 | +0.650 / +0.650 |
| 1.75% | +8.999 / +9.202 | -2.059 / -2.060 | +0.490 / +0.491 |
| 2.00% | +6.099 / +6.237 | -1.376 / -1.377 | +0.329 / +0.329 |
| 2.25% | +3.101 / +3.172 | -0.690 / -0.690 | +0.165 / +0.165 |

This supports the prelocked intermediate-area primary raw diagnostic: the fixed inputs have a clear modeled margin/area tradeoff up to the 2% tested level under the selected data-supported AVT/stress conventions. It does NOT establish a continuous boundary, successful unseen geometry, a numeric official score, or safety. The five controls share paired tapes across all conditions, and a four-seed sample mean-minus-six-SD pass is not direct six-sigma yield validation. The model's sensitivity to AVT remains material, and high-area designs can still fail raw write margin. No intermediate meets the old strict area threshold; no cell meets the old strict full guard even at the 2.5% anchor. Keep model-only exploratory evidence private and existing admission unchanged, **no adoption** or adaptive followup width selection.

Aggregate/source/lock only; no private coordinates, model weights, per-cell data, candidate identifiers or raw draw arrays.
