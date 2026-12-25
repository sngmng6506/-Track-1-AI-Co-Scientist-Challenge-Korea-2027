# Task3 practical decision: preserve geometry-residual variance prediction

## Question and contract
After the direct circuit studies failed to improve unchanged constraints, return to the scored marginal sigma_Vtsat prediction using actual provided observations (organizer synthetic device data, not silicon or a new TCAD run). All predictive comparisons use the same eight held-group folds, 80 groups per polarity with 40 provided Vtsat/logIon samples, 160 groups total and 6,400 paired draw memberships, with only complementary group labels used for any new calibration. Earlier geometry-residual model predictions reproduce to reported tolerances. No hidden score, no official target's sample size or ddof known, no modified physical law or submission candidates. This is a bounded test of useful improvement, not a search over dozens of heads.

## 1. The observed sigma label itself has substantial uncertainty
For iid normal n=40, ddof1 S, the population oracle sigma has expected sample-denominator relative absolute error 9.3519%; the MARE-optimal scale is 0.97842695 sigma with expected 9.1853%. This is a conditional normal benchmark, not a universal lower bound or evidence that a predictor accurately estimates physical population sigma. Prior ~9.29% held sample-MARE is already near that benchmark.

Across 256 balanced half-resplits of the same provided samples, average bidirectional SD disagreement is 19.667% (5–95% split quantiles 17.953–21.707%, descriptive, not confidence interval). Spearman correlation .164, rank direction agreement 55.54% and top-quintile overlap 31.04%. A specific fixed contiguous split yields 19.128% disagreement and Spearman .199. These are repeatability diagnostics using the same samples, not independent repeated physical observations or a ceiling on actual model score.
Of 20 official unlabeled MC inputs per polarity, 15 n and 19 p satisfy the fixed MC-train NN q90 support condition; 18 n and 19 p pass the nominal 1200-row support criterion. The n input-only analytic nominal-box exit mean is 38.605% vs training 28.932%; this is an exposure diagnostic, not a failure rate or hidden truth.

## 2. Scored marginal target: concrete comparison matrix
All methods below report pooled held sample SD MARE and RMSE; the direct total models do not double-count geometry, and the shape-dependent AVT carries the prior geometry term.

| Prediction strategy | MARE | RMSE (mV) | Decision |
|---|---:|---:|---|
| Existing B_RBF, geometry + constant residual AVT | 9.28597% | 3.04492 | Preserve |
| Offset_RBF, same residual model | 9.29819% | 3.04534 | Nominal benefit only |
| Direct total area LS | 9.98583% | 3.20124 | Reject |
| Direct total area proper moment | 9.98524% | 3.19532 | Reject |
| Direct total free log-area | 10.18214% | 3.29674 | Reject |
| Direct total shape residual ridge | 10.35505% | 3.39544 | Reject |
| Offset_RBF, common bounded geometry-dependent residual AVT | 9.47139% | 3.10000 | Reject |
| Offset_RBF, nonlinear geometry propagation QMC | 9.29563% | 3.04566 | Reject |
| Offset_RBF, normal n40 loss-optimal scale | 9.13161% | 3.067 (approx.) | Reject |

The four direct total comparators pass 0/8 each; shared residual shape correction across n/p passes 1/6 and worsens both pooled metrics, 65/160 groups improve, 2/8 folds. The geometry-dependent coefficient is a bounded shrinkage fit, not a newly identified physical AVT dependence. Prior R9 explored residual ML, so the new targeted low-dimensional correction is a separate replication, not a novelty claim.
The nonlinear geometry propagation integrates the independent local threshold shift analytically conditional on modeled geometry and evaluates 1,310,720 generated finite numerical geometry memberships. Both tapes and convergence check agree, MARE improves only 0.00255 percentage points (0.0275% relative), RMSE and proper variance score slightly worsen. Model-domain caveat: an unbounded Gaussian has nonzero invalid geometry probability; finite valid-node conditional moments do not establish an exact unbounded-population variance.
Scaling the predicted sigma by a constant chosen from the hypothetical 40-draw relative-loss optimum makes held MARE look 1.79% relatively better (offset) but worsens RMSE, coverage and proper variance score. The c4 normal sample-mean scaling gives <1% MARE relative improvement. None meet the prior 5% meaningful gain. The actual hidden scorer might use a larger sample or population sigma; e.g. hypothetical n=1000 ddof1 optimum is .9991655, not .9784. No downward scale adopted for physical safety or population sigma.

## 3. Is the logIon auxiliary outcome informative?
The joint Vtsat/logIon held comparison reproduces old variance and correlation fingerprints to <=4.45e-16. Under the retained offset carrier and constant AVT, mean signed cross covariance is −0.821992 predicted vs −0.821860 observed (mV·dec); predicted/observed mean correlation −0.891164/−0.888095, correlation MAE .028973. Observed cross-covariance squared discrepancy .041967 and independent disjoint-pair sampling-noise estimate .043615 (mV·dec)^2 yield a corrected estimate −.001648. A negative corrected estimate is sampling variability, not a negative loss or proof of exact covariance. Descriptive bootstrap intervals for rank-one residual covariance contrasts include zero. Joint train-only scalar fit fails both 5% superiority gates (joint Frobenius .205096→.205605, cross RMSE .204859→.205117), despite marginal noninferiority. Cross-only and logIon-only fits did not improve joint prediction either. Auxiliary outcome is unscored and not evidence to change the independent threshold residual law. Actual covariance of physical perturbations is not identified from these limited observations.

## 4. Prior work and practical choice
The Pelgrom-like perimeter-area law in multigate devices is established, e.g. Fernández et al. [IEEE JEDS 2022](https://doi.org/10.1109/JEDS.2022.3214928); ordinary variance shrinkage also established, e.g. Lu and Stephens [Biostatistics 2016](https://stephenslab.uchicago.edu/assets/papers/lu-stephens-2016.pdf). Patton [Journal of Econometrics 2011](https://doi.org/10.1016/j.jeconom.2010.03.034) characterizes robust ranking under imperfect unbiased variance proxies. The proper log variance score log(v)+S²/v is minimized in expectation at latent variance when S² is unbiased; unlike MARE, it does not intentionally reward a lower sigma for a small noisy denominator. But finite-sample comparison can still be noisy. No theoretical novelty is claimed, and normal/independent assumptions are stated.

The practical decision is to **stop this Task3 marginal head expansion**: physically structured residual geometry model remains the strongest surviving candidate, not a claim that true variance is fully solved. MARE improvements on 40-draw labels are unlikely to establish real scoring improvement unless corroborated with larger independent group observations or exact scoring contract. Prior R11/R19/R4 comparison is still unavailable. The research plan should emphasize demonstrated Task1 accuracy and transparent limitations/verification in Tasks2–6. No actual circuit yield or hidden score has been established, no candidate/guard changed.
