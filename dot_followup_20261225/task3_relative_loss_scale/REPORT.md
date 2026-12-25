# Task3 — finite-sample point loss calibration is not physical spread calibration

The 40-draw public-training group label is a noisy sample SD. In the ideal iid normal model with unknown mean and population sigma, T = S_ddof1/sigma = sqrt(chi-square(39)/39). An oracle point prediction a*sigma has expected loss E|a/T−1| when relative error is normalized by the observed sample SD; the optimal a is the median under density f_T(t)/t, hence sqrt(chi-square(38) median /39) = .9784269522. E[T] = c4 = .9936109428 is a different target, the mean sample SD. As derived in the preceding resolution study, the expected relative absolute loss with known underlying sigma is 9.35189% unscaled, 9.26802% at c4 and 9.18533% at the relative-loss optimum. The expected absolute error normalized by population sigma is instead different. This is a conditional iid-normal known-sigma benchmark, not a universal lower bound or proof that further prediction gains are impossible.

The formula changes with the target. If the truth is population sigma, known-sigma optimal multiplier is 1. For a hypothetical independent normal 1,000-draw sample SD label (not confirmed scorer truth), optimal multiplier is .999165524 (ddof1) or .998665816 (ddof0); for 40-draw ddof0 it is .966119205. Kit README identifies sigma_Vtsat as the scored output and sigma_log10_Ion as unscored, but no hidden target draw count or DDof is specified. The baseline's 1,000 local *surrogate* MC runs with NumPy std(ddof=0) are its estimation scheme, not a specification of the hidden reference target.

## Held-data replay and fixed correction

The same frozen eight polarity-specific group-held folds: each 20 held groups×40 samples, 60 other groups calibrate residual geometry+Pelgrom, nominal fitting excludes held IDs/geometries. No new fitting of multipliers, tuning, hidden labels, test candidate generation or additional simulations. B/B_RBF/offset_RBF unscaled pooled and polarity SD MARE/RMSE agree archived values to <=8.89e−16. The analytic factors were locked before execution.

| Carrier | Unscaled MARE | c4 MARE | relative-loss-opt MARE | unscaled RMSE mV | c4 RMSE mV | relative-loss-opt RMSE mV |
|---|---:|---:|---:|---:|---:|---:|
| B | 9.29386% | 9.21803% | 9.13887% | 3.04980 | 3.04453 | 3.07171 |
| B_RBF | 9.28597% | 9.21189% | 9.13576% | 3.04492 | 3.03986 | 3.06760 |
| offset_RBF | 9.29819% | 9.22281% | 9.13161% | 3.04534 | 3.04000 | 3.06708 |

The point correction modestly improves sample-denominator MARE (relative-loss-opt 1.62–1.79% relative reduction; c4 0.80–0.82%). The strongest reduction is on offset_RBF, 6/8 folds improving; none meets the previous >=5% pooled material-superiority gate. The relative-loss-opt multiplier worsens RMSE for all three. Both fixed scaling variants worsen the proper variance score in all three cases. If the offset_RBF multiplier were applied to uncertainty itself rather than the sample-SD point prediction, nominal-centered empirical 90% coverage goes from .90047 unscaled to .89453 at .9784, and 99% from .98781 to .98594. Data reused, sample labels noisy; this is not an independent sample calibration or physical spread improvement.

If and only if a linear score of 100 at zero MARE and zero at 30% MARE were used, the relative-loss-opt changes on these labels imply about +0.50–0.56 points, not an established competition score. The exact hidden scorer and actual target count remain unconfirmed; do not optimize for n=40 empirical-sample loss by default. Keep the unscaled model-derived population SD and AVT variation for all actual predictions and circuit computations, close this correction branch absent new independent target evidence. Do not modify strict thresholds or earlier candidate adoption.
