# Generic mathematical routing diagnostics
These scripts are independent mathematical examples, not device simulations, real circuit labels, or official performance. They require only NumPy/SciPy.

## Learnable routing example
`soft_hard_route.py` trains an 8-unit tanh gate to minimize the expected cost of the individual fixed Taylor experts (absolute error + false-pass penalty + coefficient cost). At inference it selects one hard expert. This is not a soft output ensemble. Function parameters are grouped; the tanh function family is unseen in training. The work units are abstract: 1, 2, 3, not a latency measurement. The original metrics were independently reproduced exactly excluding timing.

| Synthetic split | Method | MAE | Average cost units | false-pass / 4000 |
|---|---|---:|---:|---:|
| Held parameter groups | Taylor3 | .02961 | 2 | 30 |
| | simple rule | .02431 | 1.710 | 26 |
| | learned gate | .02344 | 1.671 | 26 |
| Unseen function family | Taylor3 | .02363 | 2 | 17 |
| | simple rule | .02058 | 1.656 | 25 |
| | learned gate | .01932 | 1.631 | 21 |
| | Taylor4 | .01549 | 3 | 13 |

The learned gate can trade accuracy and work, but lower average error does not imply safer constraints. The unseen-family false-pass result is a counterexample to uniform improvement. Equal-cost static mixtures chosen with reference outcomes are descriptive oracle comparators, not deployable policies.

## Conditional mathematical guards
`conditional_bounds.py` tests formulas with synthetic analytic fixtures. Let X and Y be coupled square-integrable random variables and a **verified** error bound satisfy ||X-Y||₂ ≤ δ. Then
| (E[X]-k SD(X)) - (E[Y]-k SD(Y)) | ≤ sqrt(1+k²) δ.
The constant is sharp. This follows from reverse triangle inequality, orthogonal decomposition into mean and centered component, and Cauchy–Schwarz. It applies to the common probability law, not a different physical target without an additional model discrepancy bound.

If P(|X-Y|>ε) ≤ p and p < min(u,1-u), the generalized quantiles obey
q_Y(u-p)-ε ≤ q_X(u) ≤ q_Y(u+p)+ε.
A verified local remainder on a Gaussian ball must account for probability outside the ball; finite jets do not bound remainders. Padé segment accuracy additionally requires a verified residual bound and a strictly positive denominator magnitude. A pole anywhere under an unbounded Gaussian can spoil moments. A finite-segment pole check alone is not an accuracy certificate.

A practical hybrid uses a hard admissibility guard (domain, verified remainder, constraint slack, permitted budget) before a learned routing decision. When no bound is justified, the gate must either select a permitted higher fidelity or explicitly abstain. Cost includes all preparation and routing calculations. No guarantee is claimed by generic tests for any semiconductor device or official score.

Reproduction:
- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python soft_hard_route.py`
- `python conditional_bounds.py`
