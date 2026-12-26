# WAC: all-row, cross-fitted four-depth-band adjusted association (2026-12-26)

**STOP: no promotion, new depth selection or further retuning.** A distinct observed-data check beyond the earlier 53 nuisance-confounded near pairs: use all 800 provided observations per polarity once in fixed 5×160 hash held blocks (first block matches the historical WAC ANC random split). Five training/held blocks per polarity, with disjoint design IDs and non-depth geometry, no official contexts/answers, model checkpoint refit, generated label, supplied circuit MC or candidate. Lock written before reading response values. The prior input-only balance check found depth band counts n=191/204/194/211, p=195/217/209/179, maximum absolute depth-vs-eight-geometry Spearman 0.0515/0.0517; depth predictability in preliminary degree2 Ridge OOF R² −.113/−.046. This is descriptive balance, not proof of randomized depth, conditional positivity, or causal effect.

## Method

Depth bands fixed by numeric legal range, [0,.25), [.25,.5), [.5,.75), [.75,1]. Fit train-only logistic propensity and per-band outcome Ridge, with geometry-only ridge baseline and two fixed low-degree nuisance recipes (standardized linear geometry or degree2). Outcomes log10 of actual supplied Ion and Ioff, as well as Rs=Rc+Rv+Rx and Cside=Cgc+Cfr+Cis sums of reported noisy extracted labels (secondary, not physically identified). Calculate unadjusted mean, standardized plug-in conditional mean, and augmented cross-fitted association for each band. With b a band and B actual band, the latter is average of mu_b(X)+1(B=b)(Y−mu_b(X))/pi_b(X); no clipping, no retune. Predeclared positivity diagnostics min probability ≥.025 and per-arm ESS ≥80, no causality claim even if numerically pass. This coarse adjustment is an observational association in the observed geometry distribution. It cannot establish a fixed-geometry depth intervention or transfer to the unsupported official depth contexts.

For rationale, [Kennedy et al., JRSS-B 2017 §2.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5627792/) distinguishes a covariate-adjusted association from causal dose identification and requires positivity, consistency and ignorability for the latter. [Kallus & Zhou, AISTATS 2018 §§2.1,3](https://proceedings.mlr.press/v84/kallus18a.html) likewise assumes common support and unconfoundedness for continuous off-policy evaluation. We use four predefined coarse bands, not their continuous policy method.

## Result

High-minus-low augmented contrasts shown as 100*(10^contrast−1), i.e. relative geometric means (not arithmetic means of actual interventions). A lower Rs and higher Cside are secondary extracted-label associations.

| Polarity / nuisance | Ion (%) | Ioff (%) | Rs (%) | Cside (%) | OOF Ion log MAE change (%) | Ioff log MAE change (%) | min propensity | min ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| n linear | +6.293 | −1.027 | −24.834 | +17.020 | −23.25 | +3.79 | .12655 | 184.34 |
| p linear | +6.891 | +3.295 | −24.417 | +16.379 | −29.40 | +.98 | .10807 | 169.52 |
| n quadratic | +5.892 | +.414 | −23.823 | +15.169 | −16.33 | +359.02 | .01310 | 92.99 |
| p quadratic | +8.941 | −23.211 | −30.022 | +21.208 | −18.10 | +336.88 | .00123 | 5.07 |

Both quadratic nuisance recipes fail the positivity guard; its p Ioff and other augmented extremes are unreliable and must not be interpreted as causal or reliable association. Both linear recipes pass propensity+ESS diagnostics, drive contrast and fold sign (all 5/5 per polarity); the p linear Ioff association is +0.01408 decades, failing prespecified +0.01 decade tolerance. For p linear, unadjusted log10 Ioff high-low was −.09577 versus adjusted +.01408; even after approximate marginal input balance, adjustment matters and the leakage direction is not supported uniformly. All four OOF Ion MAE values improve; all four Ioff OOF MAE values worsen. Depth-aware nuisance regressions are separate per-band fits and thus differ in complexity versus geometry-only baseline; this is a fixed prediction comparison, not attribution of the performance difference solely to depth.

Conclusion: corroborates broad depth–drive and contact resistance vs capacitance tradeoff using provided observed rows (both linear fits and descriptive plug-in contrasts). It does not support **a jointly noninferior prediction method** or universal favorable direction; no causal claim, unmeasured RO/FO3, actual score, regret, or depth suggestion. The official 15 contexts remain unsupported; do not replace R4 or infer best depth from these contrasts. Previously frozen checkpoint untouched, same guards unchanged. Prior matched pairs were confounded; this cross-sectional association does not repair missing fixed-geometry multiple-depth complementary FO3 observations.

Replay `python audit.py /path/to/authorized/kit` matches `aggregate.json` byte-for-byte; summary contains aggregate values without rows, coordinates, IDs, checkpoints or exact raw-data hashes. No new nominal model or MC. **Primary material-direction gate FAIL; STOP this family, no new sweep.**
