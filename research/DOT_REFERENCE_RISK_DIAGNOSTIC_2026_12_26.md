# 2026-12-26 — reference-anchor risk check, uncertainty and frozen design sensitivity

**Decision:** preserve all prior candidates/guards. The new nominal offset model is the strongest Task1 prediction candidate; it does not independently certify circuit risk. Official reference anchor is useful diagnostic, not population ground truth or global calibration.

## Exact reference contract
Reference_device geometry with reference_logic width n/p and Vth0 override (Task4, not Task2). Shipped logic evaluator uses average n/p off-current, shared four independent Gaussian geometry offsets, independent n/p Vth Gaussian shifts, no clipping. README/spec states reference leakage p99=3 nA **in the hidden scoring Monte Carlo**. Actual scorer seed, sample count, interpolation, reference delay and population exceedance risk are unavailable. Reference p99 is sample-tuned, not an independent high-fidelity evaluation.

## Model-only MC and conditionally integrated risk
Eight prelocked seeds, 2,000 helper draws per arm/seed; full fixed models. Mean empirical p99 (nA) B2.818435, B_RBF2.806493, offset2.810949; offset across seeds2.579–3.148, each model passes empirical cap seven of eight, same one seed exceeds. Count range11–23 per seed, mean17.125 (B and offset),17 (hybrid). Mean p99 delay7.81726/7.82270/7.82707 ps. Model differences tiny vs seed variability. Offset evaluation wall ~4.8–5.3× faster vs exact hybrid, two measured runs. All CP memberships finite; no candidate search, true MC or actual score.

Independent original locked conditional solver, cached and exact parity at 3 nA; eight prelocked QMC scrambles with the same numeric seed labels as the helper MC but a different sampler, q4096 nested, pooled model p99 by fixed numerical bracket:
| model | mean modeled P(leak>3nA) | model p99 |
|---|---:|---:|
| B | .764829% | 2.709309nA |
| B_RBF | .756087% | 2.698071nA |
| Offset | .759470% | 2.702385nA |

Second independent implementation, eight other q4096 scrambles and reversed integration direction, gives B_RBF .7165/.7258%, p99 2.6404/2.6459nA, offset .7196/.7289%, p99 2.6446/2.6502nA. Within seed/direction p99 difference max .02732nA; original solver point-probability parity ~3.2e−9. These two seed banks differ modestly; all model-conditional quantiles are below 3nA. Not evidence of actual systematic underprediction: hidden reference tuned on one empirical sample, and independent true noise/model discrepancy unknown. Do not calibrate other designs to hit 3nA by fiat.

## Finite quantile and geometry support
For illustrative iid 2,000 fixed-design draws, default linear sample p99 interpolation: K≤19 strict exceedances guarantees p99≤cap, K≥21 fails, K=20 ambiguous. At p=1%, sample-pass probability 46.98–55.91%. At modeled ~.7595%, illustrative range86.52–90.97%; observed seven/eight pass is unsurprising under a fixed-model law. Not valid inference for a tuned official design. One known reference value does not identify discrepancy at arbitrary candidate geometry.

No exactly matched nominal n/p reference rows. ksp official boundary slightly beyond empirical range; high Vth input ranks .9025/.9125. Analytic global geometry-box exit1.66719%, fixed q4096 69/4096; standardized-nearest q90 both-polarity coverage 97.34%. Six prior candidates had analytic box exit3.30–71.57% (median37.66%); reference better supported. Geometry support is a warning/diagnostic, not electrical failure probability.

## Hypothetical reference-alignment sensitivity — not applied calibration
The independent reverse integration gives model near 2.645 nA. Freeze a **hypothetical** uniform multiplicative leakage scale 3/2.645 (≈1.1342) for a sensitivity check only; equivalently compare raw modeled risk at 2.645nA. This is not a new official cap and no transferable factor is asserted. Exact frozen six/five prior shapes and old both-resolution guards:
- Six: raw joint pass1/6→1/6, mean q4096 risk1.14154→1.55749%, minimum .50910→.73049%.
- Five: raw joint pass5/5→1/5 (four fragile raw passes), q4096 mean .74856→1.03902%, maximum scenario1.21126%. Existing stressed criteria remain0 for all fixed shapes. No geometry or candidate change. Prior fingerprints exact tolerance. This shows design decisions can change under a modest illustrative discrepancy even though numerical model changes are small. It does not estimate true risk or prove any candidate safe/unsafe.

## Separate conservative nominal-screen experiment (not model output change)
For threshold-offset model ten old views, 3-fold inner train-only q95 signed log-Ioff margin .00082455–.00113881 decades; held descriptive upper coverage52.41→95.84% (range90.83–98.75). Original predicted Ion/curve unchanged. Continuum false selection .084474→.006091% (−92.79%) but missed feasible .002172→.012518% (5.76×), regret .003841→.016850% (4.39×), safe optimum83.0974→82.8390%. Grid unchanged; all ten safe-optimal/regret guards fail, no adoption. This is a conservative screening tradeoff, not conditional/exchangeable safety guarantee.

## Next practical action
Stop same proxy search; strongest Task1 alternative is frozen and delivered privately. Recover exact historical R11/R4/MC and fixed candidate archives; or access to independent actual scorer-compatible evaluations. Then use prelocked comparison and risk budgets. The reference-alignment exercise explains why light nominal margins are not robust but cannot replace that evidence. No actual TCAD/silicon score, new candidate, altered guard or submission claimed.
