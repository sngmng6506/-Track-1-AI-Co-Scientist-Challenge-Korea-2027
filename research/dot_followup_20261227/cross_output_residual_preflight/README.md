# Cross-output residual structure: necessary-only preflight

This is a **generic methodological protocol**, not a new model, dataset result, score, or claim of efficacy. It uses no particular data, model parameters, coordinates, source locations, or experiment outcomes.

## Same-input separable-kernel cancellation

Let every one of $m$ outputs be observed at the same $n$ training inputs. An intrinsic coregionalization model (ICM) uses the separable matrix-valued kernel $k(x,x')B$, where the input-kernel Gram matrix $K\in\mathbb R^{n\times n}$ and output matrix $B\in\mathbb R^{m\times m}$ are positive definite. Stack outputs by output coordinate. In the noiseless interpolation case,

$$
(B\otimes k_*^\top)(B\otimes K)^{-1}y
=(I_m\otimes k_*^\top K^{-1})y.
$$

Thus a fixed invertible $B$ **cancels** from the mean predictor for complete common-input data in this exact setting. The same algebra applies if the Gram regularizer is $B\otimes\lambda I_n$: the result is the independent scalar-kernel ridge interpolation expression with $K+\lambda I_n$. This is not a theorem that multitask learning is useless. With isotropic additive ridge/noise $\lambda I_{mn}$ instead, the cancellation generally fails: in the eigencoordinates of $B$ the effective scalar regularization depends on its eigenvalues. Missing outputs, differing inputs, nonseparable kernels, output-specific noise, singular/low-rank $B$, nonlinear sharing and learned feature representations are also distinct settings; the invertible Kronecker identity does not automatically apply. Predictive uncertainty may differ even when conditional mean expressions coincide. Any claimed gain should be compared against independently fitted scalar outputs at the same data budget and regularization conventions; a model with only a selected coordinate receiving a nonlinear residual is a separate practical baseline.

## Fixed, cross-half residual-oracle reconstruction check

A modest prerequisite for a low-rank correction mechanism is that a small, stable subspace actually describes **out-of-fit** standardized residual directions. Before data access, fix all folds/cells, rank(s), scales and thresholds. For each cell:

1. Generate classical out-of-fit residual vectors, using only each training subfold to fit that subfold's preprocessing and predictor. Retain every residual coordinate in its declared parameterization. Neither final held nor deployment outcomes may enter the preflight.
2. Partition the residual-row IDs into disjoint preset halves. On the learn half only, estimate each coordinate mean and standard deviation; reject undefined/zero scales. Learn top-two and top-three orthonormal directions by SVD. Standardize the other half with **the learned** mean/std; evaluate projection there without refitting. Reverse halves, preserving the same rule.
3. Report weighted projected-energy fraction $\|ZP_rP_r^\top\|_F^2/\|Z\|_F^2$, each direction/cell, full-rank reconstruction check, and the isotropic reference $r/m$ (only a theoretical reference, not an empirical bound). Report rank-three projector overlap $\operatorname{tr}(P_A P_A^\top P_B P_B^\top)/3$ in the declared standardized coordinate system, and coordinate-specific reconstruction/tail summaries including the primary decision-relevant coordinate. Averages must not hide unstable cells or tail errors.
4. Example fixed necessary-only gate for seven coordinates and ten prespecified cells: rank-three opposite-half energy at least 80% in **both** directions and projector overlap at least 0.80 in at least eight cells, stable in each prespecified subgroup and pooled directional analyses. Define subgroup requirements before evaluation. If the gate fails, stop the proposed bottleneck branch; do not tune rank or threshold on the same outcomes. If it passes, it only warrants a distinct prospective predictive test against full-coordinate independent outputs and the practical existing baseline.

This reconstruction is an **oracle** calculation: it has the residual vectors and does not predict unknown residuals from inputs. It cannot establish prediction improvement, uncertainty calibration, causal shared structure or downstream decision reliability. Disjoint residual-row halves may still depend through overlapping predictor-training sets; repeated folds are not an independent sample. Standardization makes coordinate energy comparable but does not translate to physical units or decision cost. A high aggregate reconstruction fraction can conceal poor behavior of an individual coordinate or rare residual tails. Actual out-of-fit predictive validation, task-aligned error measures and independent decision evidence remain essential.

Related work: [Bonilla, Chai and Williams, Multi-task Gaussian Process Prediction (NeurIPS 2007), Section 2.3](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) establishes cancellation for noiseless complete block designs. [Álvarez, Rosasco and Lawrence, Kernels for Vector-Valued Functions: a Review (2012)](https://arxiv.org/abs/1106.6251) reviews LMC and other constructions. These are established methods, not a novelty claim.
