# SRAM fixed-area width redistribution: reduced input extrapolation, worse write margins — HOLD

## Decision and locked scope

The last round showed that five FD-passing candidates did not survive supplied nonlinear evaluation. Here we test one physically motivated intervention, not a new optimizer: widen both pull-up (PU) devices from the previously fixed lower nominal width by 1 or 2 nm, reducing all equal n-device widths the same amount to keep the kit cell area unchanged. No geometry, variation distribution, target, existing guard or historical candidate is changed; all evaluated alternatives are non-adopted development designs. Previous surviving width scan varied only the smaller PD/PG at fixed PU. Missing historical private archives mean we cannot certify no earlier optimizer ever visited the same designs.

## First-order development gate

All 282 existing legal cells (192 original, 63 and 27 fixed combined-geometry variants) plus 564 predetermined legal alternatives were evaluated with the same full nominal model and four AVT conventions. Old baseline counts and metric means reproduce to <1e-8. Under the held-device-supported geometry-residual convention, strict/local raw passes fall from 5/282 and 13/282 to zero for both width increments. Zero raw or strict passes in all four AVT conventions.

| Fixed width change | Mean WM6 change (mV) | Mean nominal WM change (mV) | WM SD change (mV) | Nominal Iread change (µA) | Analytic any-box exit |
|---|---:|---:|---:|---:|---:|
| +1 nm PU / −1 nm n | −21.117 | −12.142 | +1.496 | −2.596 | 79.007% |
| +2 nm PU / −2 nm n | −46.896 | −26.076 | +3.470 | −5.184 | 74.082% |

Baseline analytic exit is 93.439%. Every pair lost WM6 and read current across all four AVT scenarios despite improved RM6. FD output variance from both n/p mismatch and geometry increased, even though isolated input PU mismatch coefficient falls. Lower input variability or better box support alone does not optimize the circuit output. These are FD/local surrogate results; current is nominal, not the MC median.

## Fixed-five input-support audit

The exact four previously used 2,000-draw tapes reproduced all 60 old support counts. All 15 nominal designs (three arm levels × five fixed cells) remain legal, equal-area, both-polarity NN-supported. Width-only escape falls dramatically, but geometry is unchanged.

| Width increment | Width exit | Any transistor/axis box exit | Geometry-only exit |
|---|---:|---:|---:|
| 0 | 75.200% | 99.003% | 96.018% |
| +1 nm | 19.638% | 96.693% | 96.018% |
| +2 nm | 1.275% | 96.053% | 96.018% |

Lg alone gives 82.648% any-role exit (upper boundary), Tis 30.243%, Tsh 22.228%; events overlap. The analytic independently modeled mean any-box risk falls from 98.999% to 96.044%; geometry alone 95.994%, limiting repair by any width-only change to around 3 percentage points. These percentages describe nominal-box support, not physical failure or a statistically calibrated guarantee; no clipping, redrawing or changed perturbation law.

## Nonlinear supplied-helper evaluation

All 10 fixed-five alternatives were legal and NN-supported; 12 independent baseline replay calls matched the prior records exactly. The 10 width alternatives × 3 AVT scenarios × 4 seeds × 2,000 draws give 240,000 modeled alternative draws (120 calls, all valid), using paired random tapes. **Raw/strict passes: 0/120**, all-four and all-mode passes zero, unchanged area, no promotion. Every paired WM6 decreased. An independent aggregate audit recomputed all metrics and counts from the private per-call results.

| Width change | AVT convention | Mean ΔWM6 (mV) | Mean ΔWM (mV) | Change in −6SD penalty (mV) | Mean Δmedian Iread (µA) |
|---|---|---:|---:|---:|---:|
| +1 | naive kit | −40.631 | −14.721 | −25.910 | −1.642 |
| +1 | geometry-residual | −36.847 | −14.423 | −22.424 | −1.646 |
| +1 | marginal-p95 stress | −37.665 | −14.485 | −23.180 | −1.647 |
| +2 | naive kit | −94.261 | −32.638 | −61.623 | −3.274 |
| +2 | geometry-residual | −86.210 | −31.972 | −54.238 | −3.284 |
| +2 | marginal-p95 stress | −87.979 | −32.113 | −55.866 | −3.284 |

The nonlinear variance penalty is larger than the nominal mean shift and amplifies the previous FD loss; physically widening PUs is not a route to lower downstream WM variance in this family. The helper uses mean-minus-six sample SD (ddof=0) and median current, not measured rare-event yield. The four seeds are repeated independent tapes across seeds and paired across alternatives, cells, and AVT modes; the 240,000 memberships are not mutually independent physical observations.

## Where the original nonlinear variance increase originates

A separate same-tape diagnostic on precisely the five *original* cells and three AVT modes matched the previous 60 nonlinear margin/current calls exactly. It contrasted linearized values evaluated on the same perturbations with nonlinear vm (opposite inverter trip), vw (write-node balance), and WM=vm−vw. Under the full residual convention, mean additional WM variance is 92.419 mV²; vw contributes +90.347 (97.76%), vm +1.328 and the −2 covariance difference +0.745 mV². The vw contribution dominates all 60 cases across the three conventions. Its SD 21.524→23.500 mV and skew 0.001→0.834 show a nonlinear asymmetric response, not simply a finite-sample shift. The same-tape mean WM change decomposes into −2.500 mV from vw and −0.124 mV from vm. There were zero root bracket failures, endpoint hits or refined bracket failures. This establishes an important *model-specific* target: write-node PG/PU balance, rather than the opposing inverter or numerical bisection. It does not establish true device variation or an independent physical calibration.

## Literature and actionable conclusion

Vyas et al. [SISPAD 2023, Fig. 5](https://in4.iue.tuwien.ac.at/pdfs/sispad2023/SISPAD2023_3-1.pdf) report a simulated GAA write-margin loss despite pMOS drive strength gain when increasing pMOS width. Pal et al. [SISPAD 2021, Figs. 8–10](https://in4.iue.tuwien.ac.at/pdfs/sispad2021/S1.4.pdf) independently identify write-delay and sheet-width tradeoffs. Their physical models/layouts differ from the kit, so these are directional motivations, not numerical calibration or new width-optimization theory. See the separate primary-source note.

Do not increase PU width in this equal-area family merely to reduce training-range exposure. The uniform PU width increase hypothesis is rejected after no raw or strict nonlinear pass; no further uncontrolled width optimization. The actual R11/R4/old candidate and MC archive and independent scorer-compatible evaluation remain the practical bottleneck. The preliminary plan retains threshold-offset learning as the demonstrated nominal prediction improvement and separately states unresolved circuit feasibility. No actual silicon, TCAD, official score or safety claim.
