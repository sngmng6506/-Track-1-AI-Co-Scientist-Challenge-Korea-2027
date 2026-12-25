# Direct observed raw CP adjusted signed-step component accounting

**Useful explanatory evidence addressing confounding in prior quartile comparisons, not an intervention, new predictor, component identification, or official equal-leak Task2 score.** Use only existing 1,200 n and 1,200 p nominal simulator training rows, with extraction-noisy reported Rc/Rv/Rx/Cgc/Cfr/Cis/Cint and separate directly supplied Cgg(.65V gate, 0V drain). Previous R25 tested reduced-feature log-CP predictive performance; previous direct observed-partial analysis estimated log curve endpoints, not raw CP accounting; previous quartile analysis used unadjusted groups. This new descriptive accounting uses eight input adjustment in one common linear matrix, no model to predict held data, no simulator/MC or candidate update.

## Fixed design and quantity definition
Prior input-only geometry contract reused exactly: 1184/1179 n/p legal rows; normalized 8-D ref distance .65=48/41, abstain N<80; .75=107/109 and .85=220/220, supported. Standardized condition/rank/input-spread gates pass for all broad and both usable local groups, plus every five balanced design-id-hash delete-group fit (minimum delete N85/87, .75 max cond1.6535/1.7223, min standardized spread .356/.436 step units). These are relative neighborhoods, not close isolated changes at exact reference.

One-side Rs=Rc+Rv+Rx, Cside=Cgc+Cfr+Cis, raw full-inversion Cbudget=Cint+2Cside. Normalize each component and its respective sum by the **same full legal polarity-specific mean total**, ×100. Supplied observed Cgg endpoint normalized separately; neither Cbudget nor Cgg equals exact FO3 load. OLS intercept plus all eight geometry/workfunction predictors, centered/scaled within group then slope scale removed, multiplied by exact signed step from spec (seven official knob inputs incl W and exclude Vth0 which is nuisance). Hence estimates are % points of broad legal mean total per signed step, not relative actual endpoint change or a same-leak retuned response. Signed ksp step is −1. Other input directions reflect official positive increments. With a common linear projection, component slopes add to total slope exactly, observed numerical max discrepancy 1.8652e−14 pp across every full/delete-group fit. This algebra does not identify individual CPs from curves.

## Adjusted full legal total association per official signed step (pp of full legal mean)
|Knob|Rs n/p|Cside n/p|Raw Cbudget n/p|Observed Cgg n/p|
|--|--:|--:|--:|--:|
|Lg +1|+5.55/+5.49|−.07/−.13|+4.40/+4.46|+4.40/+4.44|
|Tsh +.5|−.30/−.55|−.20/−.06|+1.11/+1.16|+1.13/+1.18|
|Tis +1|+1.57/+1.78|−7.38/−7.29|−2.78/−2.73|−2.77/−2.71|
|Tsp +1|+10.44/+9.98|−8.69/−8.93|−3.27/−3.39|−3.28/−3.33|
|ksp −1|+.04/−.06|−11.89/−11.68|−4.47/−4.36|−4.49/−4.40|
|logN +.2|−2.90/−3.49|−.07/+.07|−.03/+.03|−.01/+.01|
|W +2.5|−8.88/−8.87|+9.94/+9.83|+9.75/+9.76|+9.71/+9.75|

## Adjusted component accounting (same normalized pp units n/p, full legal groups)
|Input|Rc/Rs|Rv/Rs|Rx/Rs|Cgc/Cside|Cfr/Cside|Cis/Cside|
|--|--:|--:|--:|--:|--:|--:|
|Lg|+5.13/+4.99|+.45/+.47|−.02/+.03|−.02/−.06|+.00/−.00|−.05/−.07|
|Tsh|+.04/−.09|+.45/+.46|−.79/−.92|−.09/−.04|−.01/+.01|−.09/−.02|
|Tis|−.05/−.09|+.01/+.00|+1.61/+1.87|+.08/+.13|+.00/+.01|−7.47/−7.43|
|Tsp|+10.45/+10.03|−.01/+.00|−.00/−.06|−8.17/−8.21|−.64/−.63|+.12/−.09|
|ksp−1|−.05/−.04|−.00/+.01|+.09/−.02|−10.28/−10.13|−1.64/−1.64|+.03/+.08|
|logN|+.06/+.02|−.01/−.00|−2.95/−3.51|−.01/+.10|+.00/+.00|−.06/−.04|
|W|−6.45/−6.21|−1.16/−1.22|−1.26/−1.45|+4.68/+4.64|+.75/+.76|+4.51/+4.44|

Small rounding discrepancies only; precise raw normalized results and all delete ranges in aggregate.json. Tsp's Rc increase and Cgc reduction remain unmistakable under eight-variable adjustment; r=.75/.85 values Rc 10.62–11.06/10.55–10.89 and Cgc −8.77 to −8.92/−8.93 to −9.28 across n/p. W lower Rs predominantly Rc and higher Cside from both Cgc and Cis, with positive signed components material in all groups. Their exact largest component identity is unstable in n r.75 deletes (close magnitudes), do not declare Cgc uniquely superior. Tis Rx +1.61/+1.87, Cis −7.47/−7.43, consistently the major material terms; ksp decrease Cgc −10.28/−10.13 and Cfr −1.64/−1.64, Cgc dominant in all usable groups/deletes. Lg's raw Cbudget association largely Cint +4.43/+4.51 pp, W Cint +6.00/+6.07 pp, all stable. logN primarily Rx −2.95/−3.51 while adjusted capacitance association near zero. Tsh opposing weak Rv/Rx terms don't meet 1pp material floor in full group, not an established large R transport effect. The interpreted directions are specific to observed distribution and linear adjustment; noise and hidden/physical effects remain unverified.

## Stability and comparison to prior unadjusted quartile contrasts
- Full legal vs r.75/.85: across 16 total order comparisons (2 polarities ×2 supported radii ×4 totals), all top3 sets agree and stable under every five-delete check at both group sizes, total absolute rank Spearman .857–1.000. Zero prelocked stable ≥1pp sign reversals or range-separated ≥2×, ≥1pp magnitude changes for any checked total or component. This does not establish zero interactions, exact-reference validity, or physical causality; neighborhoods overlap broad data.
- Compare sign only to prior unadjusted contact-legal-subset quartile group contrast using the official direction (flip ksp). Of 72 material total/component **comparison memberships** (36 each polarity; quartile abs≥5pp, full adjusted stable abs≥1pp), all 72 signs agree. Counts include correlated terms and different normalizations (Cside and Cbudget overlap), not 72 independent tests. Quartile grouping changes the inputs jointly over much wider distances; coefficient magnitudes cannot be considered equal, calibrated or same-leak. Direction agreement after linear adjustment strengthens observational interpretation only.
- No model selection, candidate or guard change. Actual isolated per-knob same-leak FO3 ranking requires authorized independent source/evaluator plus the retuning protocol. The report explains the observed R/C tradeoffs, not a substitute for those scores or predicted safety.

Artifacts: LOCK.md, adjust.py, aggregate.json, run.log, replay.log. Only normalized aggregates and count/condition diagnostics; no raw reported CP values, private coordinates, cutpoints, ids, row outputs or predictive-model files. The script imports exact prior support/geometry/partition contract from task2_observed_partial_association_20261226/observed_partial.py (uses no new fitting within that module).
