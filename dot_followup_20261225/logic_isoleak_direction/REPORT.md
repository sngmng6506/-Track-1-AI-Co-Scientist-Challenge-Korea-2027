# Same-nominal-leak local directions on the frozen 16 INV candidates — no feasible large projected gain

This is a new bounded mechanism (not the previous speed-restored QMC risk descent or same-delay capacitance screen). Exactly the already frozen 16 risk-first conservative shapes, both offset_RBF and B_RBF carriers. No geometry candidate selection, root optimizer, risk re-evaluation, MC or actual evaluator. Previous delay fingerprint and support class membership reproduced. Both models have 15/16 valid common Vth0 central stencils. Use fixed ±1%-range independent partial steps and analytic shared-threshold compensation dVnorm/du=−partial_u(log nominal leak)/partial_Vnorm(log nominal leak), for each of eight nominal knobs and joint width. Each legal joint perturbation is actually evaluated at the linear compensation (no search); all common usable pairs meet the predeclared .002 log-leak drift tolerance. Across 132 shape-axis pairs maximum actual endpoint drift .00012732 (~.0127% nominal leak); this is approximate finite matching and an infinitesimal same-leak derivative, not a risk-preserving shape change.

| Positive knob direction | common usable | mean dlog harmonic low-gate current | mean dlog harmonic Ieff | mean dlog CL | mean dlog nominal delay |
|---|---:|---:|---:|---:|---:|
| Lg | 15 | +.579 | +.042 | +.110 | +.068 |
| Tsh | 15 | −.359 | +.037 | +.033 | −.004 |
| Tis | 15 | +.035 | −.018 | −.097 | −.078 |
| Tsp | 14 | −.043 | −.118 | −.142 | −.025 |
| ksp | 14 | ~0 | ~0 | +.164 | +.164 |
| logN | 14 | −.119 | +.040 | ~0 | −.040 |
| Wn | 15 | −.028 | +.139 | +.159 | +.020 |
| Wp | 15 | +.068 | +.188 | +.159 | −.028 |
| Wboth | 15 | +.040 | +.327 | +.319 | −.008 |

Values shown offset carrier; hybrid means virtually identical. All derivatives per unit normalized range (not achieved finite changes). Cross-model signs agree on low-gate, effective drive, CL, nominal delay for all usable shape-axis observations except nearly-zero ksp derivatives. The nominal delay gradient follows exactly dlogCL−dlogIeff_comb. Maximum analytic vs actual combined ±1% endpoint derivative discrepancy for Ieff_comb <=2.07e−5 (log derivative per normalized range), except this is still model-only.

## Prospective ±10%-range algebraic projection (unqueried design points)

For all 18 signed directions, require actual small stencils approximate leak and support, projected legal geometry/process, model-specific compensated threshold bounds, and original class support. No model evaluations at ±10% positions, no candidate chosen. Use exp(±.1*dlog metric) and the worst of both carriers; speed projection assumes original log-delay dispersion unchanged (optimistic unverified arithmetic only).

- Lg+ is the strongest local low-gate current improvement: class A 10 eligible, projected low-gate combined mean +6.31%, max +7.92%, but harmonic Ieff mean +.53%, max +.94%; CL mean +1.10%, nominal delay mean **slows by .57%**. Class B 4 eligible shows same pattern.
- Tsh− gives low-gate mean +3.64%, max +4.68% in A, but effective drive mean −.35%, max +.06%; CL −.33% and nominal delay essentially unchanged. Thus low-gate-only success does not imply sufficient combined drive.
- Joint Wn/Wp increase gives largest effective drive projection A mean+3.32%, max+3.80%, but CL +3.24% mean (near-complete cancellation; mean delay −.08%). B eligible 11, comparable.
- ksp− remains the favorable capacitance lever (A 7 eligible, mean nominal delay −1.58%, CL −1.58%, virtually no drive gain). Tis+ gives −.78% mean delay, drive −.18%.
- **0 projected ≥10% joint harmonic Ieff gain with nonincreasing CL** and **0 old speed-guard crossings even assuming unchanged FD log-delay dispersion** across every fixed sign/class; the existing 10.60%/13.03% best-case required both-drive increase at fixed load is far larger than this local mechanism.

The prior component deficit in low-gate current is descriptive, but correcting a low-contribution current alone may not bridge effective-drive deficit. Even joint width grows CL with drive. A new physical mechanism with larger both-drive effect at maintained leakage/load or independent true evaluator is needed; do not repeatedly try new combinations or extrapolate to a whole-range process change. These are local derivatives and fixed unqueried projections of the same learned model family, not actual feasible improvements, public evidence of actual p99/safety or hidden score. Preserve all candidates/strict thresholds.
