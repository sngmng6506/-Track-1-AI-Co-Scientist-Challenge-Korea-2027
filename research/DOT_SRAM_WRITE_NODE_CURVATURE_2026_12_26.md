# SRAM write-node curvature: interaction diagnosis and constrained process control — HOLD

## Scope
The prior fixed-area width change failed 120/120 nonlinear model calls. A new bounded diagnostic uses the same frozen five designs and four same-source 2,000-draw tapes, not a new design search. A distinct shared extension-doping intervention is also tested with fixed legal endpoints under unchanged constraints. These are development diagnostics using supplied circuit equations and the learned nominal model, not scorer truth or measured SRAM yield.

## Model write-node nonlinear interaction
The full-residual mode replays 40,000 original memberships; earlier nominal, FD and nonlinear margin/current metrics match exactly (additional component variance parity within 1.43e-14 mV²). The matched linear prediction and full nonlinear write-node response give 90.347 mV² extra variance on average. Full vs counterfactual ablation results are used exclusively for attribution, never to change the prescribed random draws, clip variation or claim inverse-variance safety.

| Descriptive signed attribution | Contribution (mV²) | Share |
|---|---:|---:|
| Geometry-only residual | 14.404 | 15.94% |
| Local threshold-only residual | 24.597 | 27.23% |
| Geometry × local threshold interaction | 51.345 | 56.83% |
| PG-only residual | 25.545 | 28.27% |
| PU-only residual | 8.509 | 9.42% |
| PG × PU interaction | 56.293 | 62.31% |

Rows form **two separate exact additive signed decompositions**, not one six-part partition. Each attribution is covariance of an inclusion-exclusion residual term with full plus linear values; shares are descriptive rather than independent variance components or causal effects. The corresponding interaction is the largest term in all twenty matched cell–tape pairs. The write node is a nonlinear implicit current-balance root; an isolated input noise reduction cannot be assumed to reduce the combined variance.

The supplied PG internal saturation coordinate r=Vds,int/Vdsat crosses r=1 relative to nominal for 1,589 of 40,000 memberships (3.9725%). These events account for 72.14% of the squared nonlinear-versus-linear residual. Conditional residual RMSE is 24.97 mV vs 3.16 mV outside this event. PU r crossing and overdrive/positive-part crossings are zero. r=1 is a smooth interpolation reference, **not a discontinuity, physical failure, or causal identification**. The previous 97.76% write-node excess variance result is thus refined: a PG current-regime proxy and interactions explain why simple local FD extrapolation is unreliable in this candidate family.

## Width-control feasibility
For fixed design, vw depends only on PG and PU, and simulated PD/PD2 width changes at identical PG/PU values cannot change vw for matched perturbations. At the fixed original area, max(WPG,WPD)+WPU is fixed. Original PU is already at the minimum allowed width and PG at the maximum width allowed by that area, so increasing PG or decreasing PU independently is infeasible. The official coordinates are one shared seven-knob vector and three role widths, not independent geometry/workfunction per role, write assist, or arbitrary voltage control. Changing PD may affect vm or read metrics, but it is not direct vw variance reduction. This is a bounded structural observation, not impossibility of all SRAM optimization.

## Fixed shared extension doping
The prior one-axis geometry study did not test common extension doping; lock +0.2/+0.4 in log10 N, preserving all other design parameters and the original area of each of the 282 controls. All four AVT conventions, same full-training OffsetCircuitModel, unchanged local FD diagnostic and strict/raw thresholds. Illegal endpoints are excluded and reported, not clipped. The two new shifts leave 216 and 150 nominal legal matches out of 282.

| Shared doping shift | Full-residual mean ΔWM6 (mV) | Δvw nominal (mV) | Δvw FD SD (mV) | Δnominal Iread (µA) | Full-residual strict matched base → shift|
|---|---:|---:|---:|---:|---:|---:|
| +0.2 | −1.687 | +0.605 | +0.058 | +1.649 | 5 → 4 |
| +0.4 | −3.570 | +1.389 | +0.116 | +3.356 | 5 → 2 |

Both positive shifts worsen write margin and improve reading on mean, no all-four strict pass or paired engineering-gain admission. The predicted mean log resistance decreased more for PU than PG: PG −0.03087/−0.06319 vs PU −0.04062/−0.08307; the old-root log current ratio PG/PU fell −0.00314/−0.00725. Opposing vm also fell by 0.518/1.018mV and RM6 by 2.011/4.289mV. The positive doping direction is therefore rejected, not adopted or followed by outcome-optimized searches. Prior fabricated GAA SRAM work Zhang et al. ([JEDS 2025](https://doi.org/10.1109/JEDS.2025.3531432)) also demonstrates competing writeability and read/stability effects from extension implantation, but dose and concentration are not the same controls, and the direction/magnitude cannot be transferred. The supplied perturbation law does not vary logN: this is a change in mean geometry and derived model response, not measured doping-dependent mismatch.


## Input support without nominal gate-area loss
Independently, support-only analysis on the five original fixed cells explores fixed common geometry corrections (no surrogate/circuit execution): lower Lg by 0.25 or 0.5nm and compensate Tsh by the amount needed for each nominal role's effective area to be nondecreasing, optionally center Tis. The stronger fixed exchange with centering is nominally legal for four cells, reducing average analytic any-box exit 98.941→85.096% among these matched cells, yet only 2/4 retain both-polarity nearest-neighbor support. An all-five continuous conditional support envelope achieves mean geometry-only escape 95.994→51.180% and all-axis escape 98.999→87.798%, but only 2/5 retain NN support. This is a constrained input-space diagnostic, not circuit optimization or a design recommendation. The two minimum-width PUs alone imply a 75% any-box exit floor. Nominal Pelgrom effective-area preservation does not ensure nonlinear write-node or true variability improvement. No law clipping or guard change, and no promotion.

## Observed-data nominal cross-root check
To avoid only comparing proxy models with themselves, construct 1,200 deterministic one-to-one n/p artificial pairs of held TRAIN devices: use the same five prior folds, train-only standardization of seven shared design knobs, input-only Hungarian assignment, each held device once. These are not actual SRAM observations nor legal common-geometry cells. They are an observation-anchored test of the two opposing full-gate current curves entering the supplied vw equation. All 40 previous fold/polarity/model nominal summaries reproduce exactly.

Use the eight held observed full-gate Id–Vd points to form opposing current balance and a monotone sign bracket. PWL and PCHIP roots are interpolation proxies, not exact physical or simulator truth roots. Also evaluate exact fitted-model helper root and same-observed-bracket secant.

| Model | Same-grid PWL root MAE (mV) | p95 (mV) | Exact fitted root vs observed PCHIP proxy MAE (mV) | Coarse sign bracket disagreements / 1200 | Median secant relative error |
|---|---:|---:|---:|---:|---:|---:|
| B | 0.145650 | 0.443145 | 0.285771 | 3 | 0.03530% |
| B_RBF | 0.117433 | 0.355820 | 0.272471 | 3 | 0.02341% |
| offset_RBF | 0.093582 | 0.268456 | 0.264054 | 3 | 0.00796% |

The offset model meets all 10 prelocked numerical proxy checks; relative same-grid root MAE reduces 20.31% against B_RBF and 35.75% against B. Yet all arms agree with 1,197/1,200 coarse brackets, the mean PWL-vs-PCHIP proxy difference is 1.1113mV (approximately 47 times the incremental 0.02385mV MAE gain vs B_RBF), and the observed bracket is 92.857mV wide. Both prelocked practical STOP flags hold. This is genuine held observed curve evidence for nominal accuracy, **not evidence of lower decision error, actual nonlinear variation or actual SRAM safety**. Higher-resolution observed n/p data under matched geometry and local variability or an independent circuit evaluator would be needed to validate that.

## Decision
Do not further optimize this SRAM width/positive-doping family or award physical reliability credit for reduced nominal-box exposure, a saturation-coordinate proxy, variance ablations, or smaller interpolated root error. The demonstrated method result is an observation-anchored threshold-offset predictive improvement and a useful modeling diagnosis of where local linearization breaks; current candidate admission remains unsupported. The next real validation gate is independent circuit-compatible observations and old-model/MC provenance, or a distinctly new permitted design mechanism with held observed evidence and preserved strict guard, not another broad proxy sweep. No candidate or existing strict condition changed.
