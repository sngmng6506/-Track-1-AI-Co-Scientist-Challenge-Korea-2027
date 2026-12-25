# Same-tape nonlinear SRAM write-node decomposition

Replayed exactly the earlier five fixed nominal designs, all three AVT modes and four previously fixed 2,000-draw stochastic tapes: 120,000 *modeled* draws. All sixty prior tape-level margin/current metrics and support-exit counts reproduced exactly. No new designs, randomness, physical experiment, predictions promoted or guard changes. All three roots had zero failed endpoint brackets, zero boundary-near values, and zero refined local bracket failures. Maximum absolute current-balance residual was 3.43e-11 A. The prior numerical margin loss is not a bracket or root clipping artifact under this model.

The kit defines WM=vm−vw, where vm is the opposing-inverter trip point (PD2 and PU2), vw the write-node root (PG and PU). These depend on disjoint independent local draws, so population covariance is zero in the supplied model; finite-tape covariance is not forced to zero. The first-order FD gradients (0.1 standardized SD steps) give linear predictions at the *same* perturbed samples, allowing finite-sample matched nonlinear variance change without comparing independent random samples.

| AVT convention | WM extra variance relative to matched linear (mV²) | vw contribution (mV²) | vm contribution (mV²) | -2cov difference (mV²) | vw share |
|---|---:|---:|---:|---:|---:|
| kit area | 148.815 | 146.710 | 1.439 | 0.666 | 98.59% |
| full geometry residual | 92.419 | 90.347 | 1.328 | 0.745 | 97.76% |
| marginal p95 adverse | 103.170 | 101.067 | 1.351 | 0.752 | 97.96% |

Averages over the 20 tape-cell pairs in each mode (not independent population observations). The vw contribution was larger than either other term for all 60/60 tape-cell-mode combinations. Full-residual vw SD went from 21.524 mV (matched linear) to 23.500 mV (nonlinear); vw skewness 0.0013→+0.8343, WM skewness −0.0158→−0.4621. WM empirical 1%-quantile relative to its own mean/SD was −2.274→−2.617. Mean nonlinear minus matched-linear WM shift −2.624 mV consists of vm −0.124 and −vw −2.500 mV. The model's write-node balance is therefore the direct nonlinear robustness target, rather than an opposing-inverter trip-point correction or more identical MC repetitions. The experiment does not isolate whether geometry or local threshold perturbations cause the PG/PU curvature, nor assert that changing these sizes will improve margins.

All statements are about the supplied proxy evaluator driven by learned device CP. The nominal distribution support issues remain, the empirical quantiles do not establish six-sigma tail probabilities, and no official score, true-circuit safety or yield is established. Preserve the strict constraints and hold candidate promotion.
