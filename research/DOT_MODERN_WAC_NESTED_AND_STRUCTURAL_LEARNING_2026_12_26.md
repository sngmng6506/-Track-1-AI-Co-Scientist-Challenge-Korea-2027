# WAC: training design versus physical architecture (2026-12-26)

Development only: eight reused WAC TRAIN outer views (four depth-tail, four geometry hash); holdout values not used by the per-panel fit/inner selection. Repeated use of these views across research rounds makes all comparisons exploratory, not a fresh confirmation. All current errors refer to supplied training observations, not actual circuit outcomes or the official score. No generated simulation labels used. R11/R19/R4 unchanged.

## Evidence

| Approach | Ion MARE (%) | Notes |
|---|---:|---|
| Restricted 7-component classical | 0.215708 | Original matched comparator |
| Direct endpoint RBF | 0.061162 | Strong Ion, Ioff log MAE 0.003754 |
| Fixed authentic TabM, 7 components | 0.400225 | Initial pilot |
| Nested TabM 7 components | 0.223692 | Huber 96 epochs selected in all 8 |
| Longer 7-component TabM | 0.165076 | 192 epochs better than 96 in 32/32 paired inner comparisons |
| 7-component endpoint loss | 0.286031 | Matched CP-only 0.407789; selected nonzero lambda 8/8 |
| Three-total TabM | 0.091544 | Exact positive totals, frozen component shares |
| Extended three-total TabM | **0.088753** | Huber lower than MSE 48/48 inner comparisons; 256 selected in all 8 |
| Three-total classical Ridge | 0.102774 | Matched aggregate target, no neural architecture |
| Nested matched classical | 0.102630 | Strong control; extended TabM improves Ion ~13.5% |
| Ridge + crossfit neural residual | 0.094231 | Inner selected neural branch 7/8, modest matched gain; not better than extended TabM |
| Three-total endpoint loss, matched CP-only | 0.185452 | Limited 64-epoch experiment |
| Three-total endpoint loss, nested selected | 0.188668 | Lambda zero 7/8, worsens matched gate 60 to 58/72 |
| Direct 3-output anchor, matched structure round | 0.123307 | Different fixed config/split; compare only within this round |
| Geometry-only cubic depth coefficients | 0.171747 | 5040 params, 60/72; worse than direct3 |
| Depth-dependent cubic coefficients | 0.181536 | Matched 5040 params, 61/72 |
| TabICLv2 direct 7 targets (2-cell pilot) | 0.733172 | 6/18 gates |
| TabICLv2 total 3 targets (same pilot) | 0.442883 | 11/18 gates; no expansion |

The physical structure is an exact algebraic anchor: nominal quantities remain unchanged at zero depth and positive aggregate Rs, Cint, Cside are predicted through positive multiplicative factors with fixed component proportions. Individual parasitic identification is not established. Huber improves across matched configurations; strong physical structure reduces error in both TabM and TabICL. However, more restrictive polynomial coefficients do not consistently improve prediction. TabM is not categorically superior to direct or classical methods; both target choice and training setup matter. Extended TabM Ioff log MAE 0.000261361; direct endpoint RBF is better on Ion and worse on Ioff, so no joint gate passes. Independent static audits checked 4,710 + 2,423 items (not independent retraining; some checks on shared sources). Three-total classical Ridge and all controls retain their own stated scope. No new model adoption.

## Circuit optimization

A new CPU PyTorch implementation differentiated the supplied compact/helper logic, matching nominal 150/150 outputs and archived MC forward metrics; active median ranks can change. Same-anchor, same-archive four-panel SRAM LP continuation: original FD best 1.858740% area reduction vs AD 1.824041%; AD fractions .5/.75/1 give 4/4, 3/4, 3/4 feasibility, respectively. Material and efficiency gates failed. 16 full summaries plus 128 chunk forwards vs 52 old FD objective summaries; old elapsed unavailable, no measured speed advantage. No altered guards or new candidate adoption. The AD continuation is worker-executed; independent static proposal receipt unavailable at this snapshot. Preserve negative result: more accurate gradients do not ensure nonlinear feasible steps.

## Next test

Freeze extended Huber256 3-total learner and same-target classical controls on previously unused geometry-hash partitions; do not tune to the new held results. Separately test a single matched physically meaningful log-total scaling ablation using existing exploratory views. Neither result can replace independent circuit evidence or provide an official score. Stop if no material incremental result or if unavailable actual circuit labels are the binding limitation.
