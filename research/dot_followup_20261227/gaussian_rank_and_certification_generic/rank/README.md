# Generic lower-rank Gaussian quadratic diagnostics
For a symmetric Hessian H, orthogonal eigenbasis U, eigenvalues λ and b=Uᵀa, write
Q=c+Σ(b_i Z_i+λ_i Z_i²/2), iid Gaussian coordinates after rotation.
Preserve discarded mean. A centered discarded coordinate contributes variance
b_i²+λ_i²/2. Therefore energy sorting is exact among fixed-eigenbasis coordinate
subsets of a given size (not all rotated subspaces). If all linear terms are
retained, Hessian rank truncation leaves only centered quadratic error with
variance Σλ_i²/2; omitted linear terms can be collapsed to one independent
Gaussian relative to retained eigencoordinates. The compressed linear term and
the discarded quadratic are generally dependent; do not convolve them as if
independent. The mean and variance of the whole quadratic are already exact
inexpensive formulas, so truncation is not needed for mean/SD alone.

The conditional one-sided centered residual Chernoff bound uses the residual
CGF and domain 1−tλ_i>0, or its conservative sub-gamma radius
sqrt(2 v log(1/p)) + max(0,max λ) log(1/p) (change sign of λ for the lower tail).
A reduced-model quantile at shifted probability plus the corresponding
residual radius brackets the full quadratic quantile; numerical errors must be
controlled separately. This concerns **only the full Gaussian quadratic
reference**, not the original nonlinear response or an external physical system.

Synthetic tests: λ=(4,2,.1), b=(0,0,5), one quadratic axis:
| Approach | L² error squared |
|---|---:|
| magnitude eigenvalue only, omit whole coordinate | 27.005 |
| energy-based, omit whole coordinate | 10.000 |
| preserve all linear, one eigenvalue | 2.005 |

A rotated-subspace example demonstrates that eigen-coordinate sorting is not
optimal among all rank-1 projections. The exact analytic chi-square tail,
variance recovery and CGF tests also pass.
Run `python quadratic_rank_bounds.py`. No physical data, process points, or MC.

A separate generic certified routing experiment uses exact analytic derivative
envelopes for toy functions; its hard-mask coverage and measured time do not
establish a practical advantage over a simple rule. It is included as a
mathematical control, not a trained semiconductor model. At equal coverage,
a slower method may still be preferable if it materially improves the actual
decision objective. Time is not a substitute for constraint and performance
validation.
