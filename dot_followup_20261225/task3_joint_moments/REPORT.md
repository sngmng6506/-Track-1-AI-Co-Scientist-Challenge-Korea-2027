# Held-device joint variance/covariance compatibility — no auxiliary AVT advantage

**The existing Vtsat-only geometry-residual AVT fit already reproduces the paired Vtsat/logIon covariance to within the resolution of these supplied samples.** Joint or auxiliary logIon targeting does not improve the held moment metrics. This is marginal-device model evidence, not independent physical mismatch identification or full SRAM safety.

## Locked evaluation

All existing 160 local MC TRAIN groups (80 per polarity, 40 paired Vtsat/log10(Ion) draws per group): same eight polarity/hash folds, 20 held groups excluded from the nominal fit by ID and matching geometry, 1,180 nominal train rows and 60 complementary MC groups per fold. Same unchanged offset_RBF and four geometry FD coordinates, original Vtsat-only nonnegative least-squares residual threshold coefficient. All eight fold coefficient fingerprints and prior pooled SD/RMSE in both outcomes and predicted rho reproduced (maximum difference 4.44e−16). No new simulations, held-target fit, law modification, or selection.

The predicted local covariance is G + a*x*v*v^T, with G the geometry Jacobian covariance, x inverse effective area, and v the original additive-threshold sensitivity vector. Compare the within-group ddof=1 sample covariance S to this prediction. Diagnostic alternatives fit the *same one scalar* a on complementary groups using logIon variance alone, signed cross covariance alone, or all three standardized moments jointly. The derivative direction is frozen at the original Vtsat-only fit; this is not a new nonlinear or physical law. Fixed train-only scales normalize the joint Frobenius score with both off-diagonal terms included.

| Held pooled metric | Vtsat only | logIon only | cross only | joint |
|---|---:|---:|---:|---:|
| Vtsat SD MARE (%) | 9.2982 | 9.3443 | 9.2974 | 9.2998 |
| Vtsat SD RMSE (mV) | 3.04534 | 3.06430 | 3.05262 | 3.05036 |
| logIon SD MARE (%) | 9.5023 | 9.5253 | 9.5086 | 9.5079 |
| logIon SD RMSE (dec) | .00390377 | .00391570 | .00391132 | .0039085 |
| Cross-covariance RMSE (mV·dec) | .204859 | .205625 | .205280 | .205117 |
| Standardized joint Frobenius MSE | .205096 | .206586 | .205968 | .205605 |

Mean observed covariance −.821860 mV·dec, baseline predicted −.821992 (bias −.000132), n and p biases −.002119/+ .001855. Average sample Pearson rho −.888095 vs predicted −.891164, mean absolute group correlation difference .028973. Sample rho is a finite-draw ratio, not an unbiased estimate of true group correlation. The locked joint auxiliary gates for ≥5% improvement in pooled joint and cross-covariance squared losses both fail; all 12 marginal SD noninferiority checks pass. Joint model slightly worsens the pooled joint score (~0.25%) and cross-covariance squared error (~0.25%); wins 4/8 and 3/8 folds respectively, not a persuasive new model.

## Finite group noise

For n=40 conditionally iid paired draws, use pair kernel h_ij=(Xi−Xj)(Yi−Yj)/2. The covariance S is the mean of this kernel over all unordered edges; U averages products over ordered pairs of edge-disjoint edges (independent kernels). E[U]=Sigma_xy² without the Gaussian assumption when moments exist. Hence U−2*c*S+c² is unbiased for squared discrepancy between the true group covariance and its fixed held prediction c; the efficient edge-exclusion identity is unit-checked against exhaustive products on small synthetic data. This removes each model's same estimated sample-noise term and preserves paired comparisons. Does not imply the data generator is iid: this correction has that assumption, and fold predictors are not independent replications.

Baseline empirical cross-covariance squared discrepancy .041967 mV²·dec²; estimated sampling-noise term .043615; untruncated corrected average −.001648. The analogous standardized full covariance squared loss .205096 has corrected estimate −.014696. These **negative estimates are estimator variability, not negative true squared error or proof of exact calibration**. At 40 draws/group, the noise correction does not resolve positive average structural discrepancy. Avoid interpreting apparent sample covariance errors as necessarily real model failures. All squared-moment correction identities verified; no group dropping or truncation.

## Rank-one structural contrast

Let R=S−G and beta=v2. Under the model, the threshold residual is proportional to (1,beta)(1,beta)^T; the three following contrasts should vanish in expectation if the assumed geometry/linearization and rank-one residual are correct. Held pooled descriptive means and fixed-prediction, group-resampled 95% intervals (5,000 group resamples within each polarity, no full training uncertainty):

| Contrast | Mean | Group bootstrap interval |
|---|---:|---:|
| R12 − beta R11 (mV·dec) | −.003011 | [−.014164, +.007983] |
| R22 − beta² R11 (dec²) | +.000013855 | [−.000012176, +.000041871] |
| Orthogonal residual variance (dec²) | +.000008482 | [−.000000470, +.000017887] |
| Observed cross covariance minus model (mV·dec) | +.000132 | [−.031987, +.031952] |

All these intervals include zero; they are descriptive and do not certify equality, model validity, independence of physical causes, or generalization. The sample residual matrix has a negative eigenvalue for 88/160 groups, which is not a population PSD violation or a sufficient reason to modify the law: removing a modeled G from noisy S need not preserve positive semidefiniteness. No measured geometric perturbation or CP variation is supplied to identify correlations or physical residual sources.

**Decision:** retain the previously validated residual AVT convention for Task3; auxiliary logIon targeting not supported here. These supplied paired moments do not supply evidence requiring a different local covariance mechanism. They do not verify the nonlinear circuit tails or SRAM joint law because circuit outcomes and realized input perturbations are not observed. Preserve the original variance and candidate guards.

Reproduction: authorized kit and prior `vt_offset_task3/aggregate.json` required; `python joint_moments.py`. `public_compact.json` aggregate-only (no fitted fold coefficients, per-group values/IDs, candidate coordinates, raw draws, or weights). No actual score or safety claim.

Verification: observed and predicted cross-covariance signs are both negative in all 160 groups (agreement 160/160). Separate process replay reproduced aggregate bytes exactly (SHA256 check PASS). Compact file 18,993 bytes; arithmetic check confirms each ordinary-minus-noise score equals its reported corrected score.
