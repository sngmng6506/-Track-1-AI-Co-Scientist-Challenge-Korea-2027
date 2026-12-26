# H6 variability likelihood — increased coefficient precision is not a meaningful held performance gain

H6c reports improved variation-coefficient error (2.7–2.9% to 1.6%). Exact H6 discovered carrier, calibration code, and definition of coefficient error are not public, and the latent true coefficient/official target is not supplied. This report does not reproduce or invalidate the H6 recipe.

A prior one-output heteroscedastic likelihood fit already failed materiality (commit c12bd0a6: held SD MARE 9.6032→9.6338%), and prior bivariate moment least-squares also failed (d4a5840). The distinct locked experiment uses the full paired observed Vtsat/logIon Gaussian covariance likelihood. Fixed original offset_RBF nominal model, local geometry ±.1σ stencils, one nonnegative rank-one threshold variance coefficient. Same view and original finite-difference linearization for both estimators. The exact historical eight polarity/group folds exclude each nominal held counterpart by ID and exact geometry (1,180 nominal train +60 MC groups per fold, 20 held), 160 actual provided observed MC groups ×40 paired draws. The baseline reproduces five archived pooled metrics within 8.9e−16. No new MC, no synthetic training labels, no hidden data, no additional parameter search.

Fit C_i(a)=G_i+a H_i, H_i=area_i^{-1} v_i v_i^T (v_i is the baseline threshold sensitivity, fixed for both arms). LS estimates a from Vtsat only; candidate minimizes the sample-centered Gaussian covariance objective .5[log det C_i+tr(C_i^{-1} S_i)] on complementary groups. S uses ddof=1 from 40 observations (39 residual contrasts). Bivariate sample-centered likelihood is an observable covariance scoring rule; it is not a future-group mean predictor. Positive definite G and C enforced, rank-one determinant reduction yields one bracketed stationary point in each fold under the fixed dense scalar scan. No post-outcome fold selection.

| Metric | Previous LS | Joint covariance likelihood |
|--|--:|--:|
| Vtsat held SD MARE | 9.298187% | 9.292605% |
| Vtsat held SD RMSE | 3.045339 mV | 3.029089 mV |
| logIon held SD MARE | 9.502353% | 9.496011% |
| Joint held NLL (same scaling) | 6.99954825 | 6.99949508 |
| Conditional Gaussian plug-in relative AVT SE (fold mean) | 2.140% | 1.869% |
| Empirical group-sandwich relative AVT SE (fold mean) | 2.112% | 1.768% |

Both SE diagnostics treat the fitted carrier, derivative/covariance structure and independent group convention as fixed. They are estimated sampling precision of sqrt(a), not true absolute coefficient error, confidence guarantees or independent replicates. Fold training pools overlap. The candidate does produce a smaller model-based plug-in SE (~12.7% relative) and group-sandwich SE (~16.3% relative), but held predictive SD MARE improves only 0.00558 percentage points (~0.060% relatively); n-polarity MARE worsens 9.49728→9.52766%, pooled joint log score improves just 0.00005317 nats, with 3/8 fold wins (4/8 Vtsat MARE). Nine of 12 gates pass; the 5% pooled MARE and both .02-nat polarity joint NLL gates FAIL. No adoption.

**Implication:** more efficient estimation of a scalar residual variation parameter is plausible; it does not show a material Task3 score increase or circuit safety improvement. The formulation remains conditional on simulated public observations, geometry law, Gaussian score and locally linear covariance. H6's exact method would need a source-matched, held-group replay, and any effect on candidate portfolios must be evaluated under explicit variation uncertainty. No hidden scoring seed fitting, new design selection, raw data, fitted coefficients, or actual score.
