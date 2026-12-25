# Task2 same-leak roots: refit stability does not resolve nominal-boundary truth

**Five nominal offset-model refits agree on the Tsh over-bound root, but the error scale of the observed leakage labels is too large to resolve its true sign using these data alone.** Keep the nominal-range HOLD (not an official failed row), do not clamp or change the target.

## Contract and locked check

The authorized starterkit README states Task2 is the mean error in FO3 delay-change percentage points for the seven fixed IRDS knob steps, Wn=Wp=20 nm, restoring nominal reference INV leakage by retuning only the work-function input (W itself changes for its designated knob step). Baseline `task2.py` computes n-only Ieff/Ioff/Cgg/Rs changes, complementary FO3, and 30 bisections over work-function [.2,.7], returning a seven-row table; official scoring uses delay change, not a submitted retuned design coordinate. The compact helper's INV leakage is the mean of complementary n and p Ioff. Task4's stochastic p99 reference is a different contract. Nominal general design bounds [.25,.50] Vth0 are a distinct internal extrapolation guard; the guide does not state that Task2's diagnostic retuning root is a separately submitted feasibility constraint. Thus a numerical root can be valid beyond the nominal domain while its physical prediction remains uncertain; the original nominal HOLD is retained.

Exact fixed recovered seven-CP carrier and offset_RBF recipe, prior 5×2 polarity OOF folds (960 train/240 held per polarity), 2,400 original nominal leakage observations for calibration only, seven fixed roots each fold with model-own reference, original 101-grid and Brent precision. Full-data fixed Tsh fingerprint and archived OOF absolute Ioff p95 fingerprint both **exact 0 discrepancy**. No new model parameter tuning, candidate selection, true evaluation, hidden/test labels, or change to the same-leak objective.

## Refit stability

- All 35/35 central roots numerically valid; all 35 ranks and all 35 delay-change signs agree with full data model.
- 30/35 within nominal Vth0 domain: six knobs pass all five, Tsh fails all five. Maximum absolute delay shift vs full across 35 is .005185 percentage points, a model refit variation only (not accuracy).
- Tsh positive overflow **52.051–57.284 µV**; corresponding nominal-upper endpoint leakage relative to same-model reference **+0.167644–+0.184508%**. Full model +56.540 µV and +0.182112%. Earlier current-solver precision change is just ~5.14e−11 V, so not an arithmetic artifact.
- Fold local log10 leakage derivative near nominal upper endpoint approximately −13.9754 decade/V.

Stability to leaving out one fifth of the nominal labels is evidence of this particular learned response, not true circuit accuracy. Models share the same architecture and four fifths of training labels; this is not an independent ensemble guarantee.

## Conditional measurement-size sensitivity (not a confidence band)

From each fold's held *individual-device* absolute log10(Ioff) discrepancies, use the two preregistered empirical order-statistic radii (ceil((240+1)q), q=.95 or .9875), for each polarity independently. Since target/reference geometry are fixed and not exchangeable held rows, these radii are just plausible error-size scenarios; correlation, domain shift and simultaneous validity are unknown. If these numbers hypothetically bound each actual log error at reference/endpoint, apply worst signs to the two complementary currents and two points. Also propagate exact lower/upper leakage ratio envelopes through same monotone model root to show conditional sensitivity if the radii bounded the error uniformly over the entire threshold search interval. This is not a conformal or stochastic root interval, and no scenario is used as new target or submitted root.

| Radius | Mean lower/upper endpoint relative leakage (%) | Mean lower/upper root relative to nominal upper (µV) | Endpoint unresolved / root straddles |
|---|---:|---:|---:|
| empirical 95% | −0.25996 / +0.61842 | −80.892 / +191.585 | 5/5 / 5/5 |
| empirical 98.75% | −0.49445 / +0.85553 | −154.038 / +264.730 | 5/5 / 5/5 |

All five conditional bands cross the nominal-boundary sign. The raw 95% individual-device OOF absolute error is .000927530 dec; these fixed scenario results do not imply that the particular reference or Tsh error is this large, just that the available global empirical residual scale does not establish a margin as small as the model's point prediction.

## What would resolve this?

The full-model nominal-upper endpoint/reference leakage ratio is 1+p with p=.0018211189. Suppose two **paired actual scorer-/experiment-compatible aggregate leakage evaluations** each have unknown signed relative error bounded by epsilon with respect to truth. The worst case sign resolution from an observed ratio 1+p requires epsilon < p/(2+p), about **0.090973%** per point (or a corresponding uniform per-polarity multiplicative log bound < **.000395091 dec**). For direct measurement of the ratio, the required precision is the small ~0.182% separation from one. The OOF p95 of .00092753 dec is 2.348× the per-point half-log threshold. This is a measurement target conditional on the modeled separation, not a confidence level, error tolerance guaranteed by current simulator, or a bound on true separation. If actual measured ratio differs, recompute requirement from it.

The supplied nominal data do not contain identical true reference and Tsh endpoint per-polarity matched geometries; prior high-Vth observed directional secants changed nuisance coordinates and used interpolated drive proxy, hence cannot resolve a 56 µV retune. Obtain the exact paired aggregate INV leakage (or per-polarity off currents) at the official reference and the fixed stepped Tsh geometry at nominal upper Vth0 from a genuine authorized evaluator; that resolves the sign when measurement precision suffices. Exact true same-leak delay needs the true bracket/retune and corresponding actual FO3 response, not just current sign. If those evaluations remain unavailable, retain HOLD and the existing Task2 artifact.

No official grade, physical accuracy or candidate change. All files aggregate-only except source/lock/logs. Serialization-only retry: the first complete computation hit NumPy int64 JSON conversion for sign counts; converting that count to Python int only (no numerical/model changes) reproduced the fixed protocol and emitted this summary.
