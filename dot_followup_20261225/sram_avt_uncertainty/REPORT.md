# AVT calibration sampling-sensitivity diagnostic (model conditional)
The full frozen OffsetCircuitModel and supplied local Vtsat observations (80 geometry groups × 40 observations per polarity) reproduce the previous full geometry-residual least-squares fit. Local geometry's fixed FD contribution is on average 31.36% (n) / 28.04% (p) of each group's observed sample variance. The naive total-variance fit agrees exactly with the kit_area AVT construction; applying this naive coefficient on top of the model's geometry variance counts that contribution in both terms under the model's independent additive variance approximation. Direct held-fold fit/coverage results are separate; they are needed to judge predictive adequacy.

| AVT diagnostic (mV µm) | nFET | pFET |
|---|---:|---:|
| Full geometry-residual | 1.016031 | 1.125202 |
| Existing R19 reported | 1.015985 | 1.125255 |
| Full naive total / kit_area | 1.217989 | 1.317515 |
| Group-only bootstrap p5 / p50 / p95 | .986258 / 1.016400 / 1.046597 | 1.092487 / 1.124357 / 1.161377 |
| Two-stage ordinary bootstrap p5 / p50 / p95 | .953398 / .996479 / 1.040964 | 1.057653 / 1.104542 / 1.155028 |
| Two-stage finite-resampling bias correction p5 / p50 / p95 | .971503 / 1.014975 / 1.059777 | 1.076857 / 1.123971 / 1.174936 |

Each of the 2,000 deterministic geometry-residual bootstrap estimates (per polarity and each stated variant) lies below the fixed naive kit_area full coefficient. The bias-corrected nested median is close to the full residual point fit and R19. This gives a narrower, interpretable conditional sampling sensitivity than selecting the naive constant as an arbitrary adverse model. The nested variant rescales bootstrap sample variance by 40/39 because an empirical distribution with 40 observations has population variance 39/40 of the original ddof=1 sample variance. Reported ordinary nested and group-only results are deliberately retained; the nested resampling can include additional within-group sample variability compared with resampling observed group statistics alone.

**Limits:** Bootstrap percentiles are descriptive sampling sensitivity given frozen model/FD contributions, reused TRAIN data, and the specified empirical group resampling. They are not a validated confidence interval for the physical AVT or a simultaneous risk guarantee. They cannot account for structural model error, unknown within-group dependence/geometry perturbations, or missing circuit-level local correlation/failure outcomes. The bias-corrected marginal p95 values may serve as a fixed model-conditional adverse sensitivity in the existing locked SRAM controls, but not as a 95% joint certificate or a replacement for true independent evaluation. No new simulator runs or design selection occurred. Only group-level aggregate diagnostics and executable source are public-safe; no sample rows, coordinates or model checkpoints are stored in the output.
