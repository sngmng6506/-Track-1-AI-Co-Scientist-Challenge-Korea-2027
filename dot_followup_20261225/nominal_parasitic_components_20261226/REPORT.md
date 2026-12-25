# Observed nominal reported parasitic R/C composition and knob associations

**Report-ready descriptive support for the official knob-specific parasitic explanation, not a physical identification or Task2 rank intervention.** Direct 1,200 n and 1,200 p simulator-generated nominal training observations only, using the supplied extraction-noisy CP labels (kit: 1–2% noise) and separate observed Cgg endpoint. No actual measured silicon, new solver, fitted surrogate, MC, test labels, model or candidate changes. Scoped duplicate search: R5 recovery established curve-identifiable aggregate sums and fixed mean reported component shares; R25 tested constrained physical features/predictive errors and reported Rx/Cfr trends; prior local_direction nominal capacitance perturbations used a fitted model and six designs; none of the inspected work quantified whole observed component composition dispersion and exact additive high/low-group contrasts for all official inputs. No novelty claim for arithmetic or device physics.

## Section-specific quantities
- One-side resistance Rs=Rc+Rv+Rx; fixed kit current law includes two-side drain drop, so multiplying all lengths by 2 doesn't change component shares. Rc contact, Rv epi vertical, Rx extension; reported/extracted labels not individually identified by current curves.
- One-side Cside=Cgc+Cfr+Cis (gate/contact, outer fringe, inner spacer). Raw full-inversion gate-capacitance **budget** Cint+2Cside (intrinsic + both sides), not exact Cgg or circuit load. Kit Cgg depends on the intrinsic inversion weighting; directly supplied endpoint Cgg(Vg=.65,Vd=0) remains a distinct observed outcome. FO3 cl additionally includes fanout, input/output effective capacitance, junction and wire load.
- Report rowwise component fraction, then average across 1,200 rows, not ratio of average CPs. All component labels positive/finite; shares sum to one numerically.

|Budget|Component|n mean% [p05,p95]|p mean% [p05,p95]|
|--|--|--:|--:|
|Rs|Rc|76.40 [67.51,83.32]|74.08 [64.52,81.84]|
|Rs|Rv|14.13 [11.02,17.37]|14.62 [11.50,17.96]|
|Rs|Rx|9.48 [3.80,18.36]|11.29 [4.49,21.06]|
|Cside|Cgc|55.33 [43.06,66.33]|55.48 [44.63,66.06]|
|Cside|Cfr|9.01 [7.30,10.60]|9.06 [7.32,10.53]|
|Cside|Cis|35.67 [23.82,49.26]|35.46 [23.94,47.65]|
|Raw C budget|Cint|62.44 [54.98,69.34]|62.75 [55.05,70.17]|
|Raw C budget|2Cgc|20.85 [14.77,27.94]|20.73 [14.99,27.76]|
|Raw C budget|2Cfr|3.38 [2.58,4.18]|3.36 [2.61,4.12]|
|Raw C budget|2Cis|13.33 [9.35,19.14]|13.16 [9.14,19.00]|

Absolute aggregate component/total values are omitted from this report. Relative raw-budget and observed Cgg magnitudes are close but not equal: observed/raw-budget ratio p05–p95 n [.98568,1.01278]/p [.98649,1.01306]; observed Cgg exceeds raw budget in 586/579 rows, consistent with noisy labels and different intrinsic weighting, not proof of which component is erroneous. Rank correlation .99836/.99847; no inference of individual parasitic identification or exact bound/load.

## Conditional-on-panel marginal knob contrasts
Each group compares input's upper quartile versus lower quartile using fixed input thresholds, other inputs free to vary. Difference in endpoint/component group means, divided by that polarity's full observed mean of the corresponding total ×100. Values are **percentage points of full mean total** (not percent of high-low effect or one-knob step response). Components sum exactly by arithmetic (max additivity discrepancy 1.315e−13 pp across full/legal checks). All seven official knobs include W, exclude retuned Vth0; rows below are **increasing raw input**, so the official ksp decrease is opposite sign direction, not equal magnitude. This is not actual isolated step/constant leakage or official ranking.

|Raw input higher|Rs n/p %|Cside n/p %|Raw C budget n/p %|Observed Cgg n/p %|
|--|--:|--:|--:|--:|
|Lg|+15.79/+16.76|+1.20/+2.07|+13.84/+14.76|+13.82/+14.71|
|Tsh|−1.47/−1.37|+.01/−.54|+4.21/+3.53|+4.23/+3.56|
|Tis|+5.19/+7.12|−22.47/−24.89|−9.16/−9.61|−9.14/−9.54|
|Tsp|+31.25/+30.67|−25.87/−29.31|−10.14/−12.07|−10.19/−11.90|
|ksp|+.71/+1.22|+25.89/+27.09|+9.12/+10.22|+9.18/+10.29|
|logN|−10.90/−9.42|+1.67/−3.38|+.74/−2.78|+.77/−2.84|
|W|−26.46/−26.10|+29.78/+30.81|+29.85/+30.24|+29.70/+30.19|

Spearman raw total Rs with Lg +.326/+.329, Tsp +.658/+.663, W −.572/−.570, ksp +.013/+.019; Cside Lg +.027/+.033, Tsp −.478/−.514, W +.559/+.555, ksp +.466/+.496. Direct observed Cgg for same four Lg +.370/+.391, Tsp −.262/−.298, W +.810/+.813, ksp +.227/+.267, consistent with prior independent rank analysis. Full component-specific Spearman and 7-input total/component values are in aggregate.json.

### Exact additive contrast decomposition (pp of full sample mean total; n/p)
|Input|ΔRc/Rs|ΔRv/Rs|ΔRx/Rs|ΔCgc/Cside|ΔCfr/Cside|ΔCis/Cside|
|--|--:|--:|--:|--:|--:|--:|
|Lg|+14.42/+15.12|+1.28/+1.31|+.09/+.33|+.72/+1.64|+.02/+.25|+.47/+.18|
|Tsh|−.39/−.58|+1.15/+1.34|−2.23/−2.13|−.63/+.39|−.05/+.10|+.69/−1.02|
|Tis|+.02/+1.05|+.05/+.26|+5.12/+5.81|+.12/−1.67|+.02/−.27|−22.62/−22.94|
|Tsp|+31.49/+31.44|−.01/+.14|−.23/−.91|−24.31/−25.78|−1.88/−2.08|+.32/−1.44|
|ksp|+.83/+.99|−.01/+.19|−.11/+.04|+22.67/+22.78|+3.63/+3.67|−.41/+.65|
|logN|+.80/+3.25|−.21/+.20|−11.49/−12.87|+.05/−2.51|+.09/−.30|+1.54/−.57|
|W|−18.84/−19.01|−3.40/−3.46|−4.22/−3.63|+13.52/+14.47|+2.18/+2.25|+14.07/+14.09|

Numbers can have cancellation; they sum to the preceding table totals before rounding. In the raw C budget, W's Cint contrast +18.63/+18.71 pp and twice sidecap +11.22/+11.52 pp; Lg's Cint +13.39/+13.99 pp almost accounts for the corresponding +13.84/+14.76. Tsp's 2Cgc contribution −9.16/−9.65 pp, Tis's 2Cis contribution −8.53/−8.59 pp, ksp's 2Cgc contribution +8.55/+8.52 pp. These are observed arithmetic contribution differences, not isolated causal derivatives or latent parameter identification.

## Reliability and practical interpretation
- All 38 prelocked material absolute total contrasts ≥5% (n19/p19 among 28 per side) retain sign within the same contact-legal subset n1184/p1179. Max shift over all total contrasts 1.78 percentage points (p). Fixed 1,024 row-bootstrap resamples per side: min same-sign frequency across those 38 is 1,023/1,024; 0 of 38 empirical 2.5–97.5% contrast intervals include zero. This is descriptive finite-panel resampling only, not an iid-population confidence guarantee. Exact aggregate reproduced fresh process.
- Tsp higher group has markedly higher Rc-based Rs and lower Cgc-based parasitic C, consistent with the kit geometry contact-length constraint and spacer separation; don't optimize Cgc alone. Tis higher group shows higher extension contribution Rx and lower Cis; logN higher group shows substantially lower Rx. ksp's higher group has Cgc/Cfr increase and negligible Rs relation (bootstrap Rs sign intervals include zero on both polarities). W trades lower resistance and much higher C/load-related magnitude; Lg mostly contrasts Rc and intrinsic Cint. Tsh Rs changes weak (interval includes zero) but opposing Rv and Rx component trends; don't infer isolated transport effect. These observations can support the physical interpretation of existing modeling decisions, but the CP labels contain noise and other geometry varies.
- Broad association does not prove real isolated geometry changes, legal single-step response, effective drive, causal component losses or actual circuit improvements. Need matched source evaluation under contest retuned same-leak definition to validate FO3 ordering. Existing models, candidate and strict conditions stay untouched. No additional component modeling/search justified from these arithmetic results.

Preserve LOCK.md, decompose.py, private aggregate.json (all per-feature metrics), public_compact.json (no absolute component/total magnitudes, coordinates or input cutpoints), run.log, replay.log and REPORT.md; all rows/coordinates and raw supplied files remain private.
