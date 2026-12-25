# Matched write-node curvature decomposition, full-residual AVT

The previous component diagnosis located almost all extra nonlinear WM variance in the write-node voltage vw. This diagnostic uses exactly the same five frozen nominal cells, full geometry-residual AVT and four existing 2,000-sample tapes (40,000 previously modeled perturbations). Zero discrepancies on prior margin/current comparisons, no redraws or new designs. Matched nonlinear vw variance increment agrees with prior artifact to 1.43e−14 mV². All ablated and actual write-node roots passed endpoint and refined local bracketing checks. Relative to matched same-tape FD, vw SD 21.524→23.500 mV.

## What contributes to nonlinear variance

For geometry and local zvt, compute four deterministic responses (both nominal, one group varied, the other varied, both varied) at identical underlying tape points. Use previously locked 0.1 SD FD gradient for linear comparison. Residual exact expansion e=e_geometry+e_zvt+e_interaction and the signed empirical covariance identity Var(full)−Var(linear)=Cov(e,full+linear) give additive attribution of the *extra* variance. The same calculation can be done for role PG versus PU. These are alternative signed partitions of one increment, not a unique causal Sobol decomposition; standalone extra variance terms need not sum to full extra variance.

| Partition | Signed variance contribution (mV²) | Share of mean extra variance |
|---|---:|---:|
| Geometry | 14.404 | 15.94% |
| Local threshold zvt | 24.597 | 27.23% |
| Geometry × zvt | 51.345 | 56.83% |
| total | 90.347 | 100% |
| PG | 25.545 | 28.27% |
| PU | 8.509 | 9.42% |
| PG × PU | 56.293 | 62.31% |
| total | 90.347 | 100% |

The interaction is the largest positive signed term in **20/20 tape-cell combinations** under either partition. Mean shift from nonlinear rather than matched linear vw is +2.500 mV (geometry 1.085, zvt 1.263, interaction 0.152 mV; alternatively PG 1.757, PU 0.616, interaction 0.126). Isolating geometry gives standalone extra variance +13.364 mV², zvt +22.231 mV²; PG alone +23.324 mV², PU alone +7.676 mV². Interaction cannot be approximated by these standalone results. In particular, the PU-width-only hypothesis does not address the majority attribution by itself.

## Smooth saturation interpolation and residual concentration

The supplied current function uses r=positive_part(internal Vds)/(0.06+0.25*vgt) with smooth saturation interpolation; r=1 is a natural crossover, not an abrupt branch switch. The internal quantities include the model's series resistance voltage drop with the solved current. Mean nominal ratio r averaged across the fixed tape-cell combinations is 0.616 for PG and 3.523 for PU. PG crosses r=1 relative to its nominal point on 1,589/40,000 existing full perturbations (3.9725%); PU crosses zero times. No crossings of internal normalized gate overdrive 0 or internal Vds positive-part boundary for either device. The small crossover subset accounts for **72.14% of matched vw linearization residual squared error**, conditional RMS 24.97 mV vs 3.16 mV outside it. The root itself is solved correctly; the approximation error comes from nonlinear device/current coupling, including geometry×threshold and PG×PU interactions, in this supplied learned-model circuit.

A useful subsequent hypothesis is a design with sufficient PG crossover headroom assessed by full nonlinear Monte Carlo. The diagnostic does not show that r=1 is a physical boundary or that forcing fewer such points will improve true WM; crossover identifies an observed nonlinear-residual subset, not a causal or calibration certificate. Do not clip r or perturbation values, do not adopt an extra safety criterion or alter official/strict thresholds from this exploratory diagnostic. The unbounded perturbation support caveat and lack of independent actual evaluator remain; no official score or true SRAM yield can be claimed.

Source, lock and aggregate are public-eligible; private nominal designs and model outputs remain private.
