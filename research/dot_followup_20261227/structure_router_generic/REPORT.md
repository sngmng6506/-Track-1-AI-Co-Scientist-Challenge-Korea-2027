# Generic structural-feature ablation: equal order4 Taylor information

**Decision: no learned router adoption from this round.** The independent families and shifted support show genuine variation in which approximation is best, but this prelocked small-gate optimization collapsed to fixed T4. No circuit/competition data, simulation, device fitting, physical labels, MC or hidden scoring were used. This test is not evidence about actual semiconductor performance, safety or walltime.

## Fair comparison

All arms are supplied the same mathematical order4 jet and same six candidate predictions. LOW sees only the degree0–2 prefix as features (8 inputs); RAW4 sees the full raw jet and corresponding terms (13); DECAY adds normalized terms, sign and magnitude ratios (28); SHAPE adds recurrence tests, segment denominator minima and guard flags (44). Therefore RAW4 vs LOW separately distinguishes collecting extra coefficients for the *router* from mathematical feature transforms on the same coefficients. There is no change in expert budget across policies. No future-order value, family ID or true parameter metadata enters a gate.

Six experts T2/T3/T4/P11/P22/P31; guarded Padé matches series coefficients, rejects nearly singular solves and denominator margin<.15 on the whole segment, and falls back to T4. This guard is not a remainder-error certificate. A simple prelocked rational-recurrence heuristic, the fixed experts, and the pointwise hindsight oracle are comparisons. Training uses 2,400 function groups×3 locations, 650 iterations of the same cost-sensitive softmax loss for each linear or 12-unit MLP gate. All gates select one discrete candidate using hard argmax; no blended outputs. Both weights and normalizers fit training-only data. Same-family holdout 800 new groups×3 rows; longer-segment/outer-parameter holdout 800 independent groups×3 rows; wholly unseen tanh/log1p/Gaussian 900 groups×3 rows. Every group consists of a common function with three evaluations. All eight gates fixed before scoring, with no tuning to rescue a losing arm.

## MAE results (dimensionless; lower better)

| Policy | Same-family | Longer-segment shift | Unseen families |
|---|---:|---:|---:|
| Fixed T2 |.0084170|.4065070|.0061759|
| Fixed T3 |.0034842|.2196928|.0020520|
| Fixed T4 |.0016148|.1273577|.0006330|
| Fixed P11 |.0121108|.4572060|.0116955|
| Fixed P22 |.0034225|.1528343|.0002631|
| Fixed P31 |.0024765|.1100921|.0015858|
| Deterministic recurrence rule |.0023279|.0965010|.0003351|
| LOW MLP |.0016148|.1273577|.0006330|
| RAW4 MLP |.0016148|.1273577|.0006330|
| DECAY MLP |.0016148|.1273577|.0006330|
| SHAPE MLP (primary) |.0016148|.1273577|.0006330|
| LOW linear |.0016148|.1273577|.0006330|
| RAW4 linear |.0016148|.1265077|.0006330|
| DECAY linear |.0016148|.1273577|.0006330|
| SHAPE linear |.0016148|.1279343|.0006330|
| Hindsight oracle |.0009157|.0552662|.0002300|

Every MLP selects T4 for all three held sets (7,500 rows). Same-family worst-family MAE .0062206; region shift .2538017; unseen family's .0012358; identical to fixed T4. Several linear gates choose P31 partly, but its selected values nearly coincide with T4, and no robust all-set superiority. RAW4 linear's small shift-average improvement comes with worst-family .2542540 > T4 .2538017. SHAPE linear worsens shift average and worst (.2561079). This result does **not** establish structural features useless for all training objectives or settings; this one locked expected-risk objective/optimizer produced collapse. More hyperparameter tuning on these held sets is not justified without changing the research question and holding fresh data.

### Structural recurrence heuristic and conditional advantages

| Set | T4 oracle match | Rule oracle match | P22 oracle match | T4 worst family MAE | Rule worst family MAE | P22 worst family MAE |
|---|---:|---:|---:|---:|---:|---:|
| Same-family |42.67%|53.21%|40.25%|.0062206|.0091765|.0134550|
| Longer-region |25.92%|47.88%|18.46%|.2538017|.2951617|.3758054|
| Unseen types |20.19%|64.85%|91.37%|.0012358|.0007479|.0006398|

The rule worsens in-distribution MAE, improves region-shift average by ~24.2%, and improves unseen-family average by ~47.1%, but worsens worst-family MAE in the first two sets. On unseen types, fixed P22 beats both rule and T4 (≈58.4% lower average MAE than T4); it is not uniformly preferable. On the pure first-order reciprocal family P11 and P31 are exact to roundoff; P22 correctly rejects a singular two-denominator system and falls back to T4. P22 guard-valid fractions are 73.04%/69.79%/99.93% across the three held sets. A larger method menu is justifiable for such mathematical structure but the ranking is distribution-dependent. Hindsight oracle match here means within 1e−8 absolute error of best available expert, so close numerical ties counted.

## Exact information-limit witness (no sampling argument)

At z=.9, r=.6:
- f(z)=1/(1−rz)
- g(z)=1+rz+(rz)^2+(rz)^3+(rz)^4

Their order4 jet at zero is exactly equal: c0..4=[1,.6,.36,.216,.1296]; all features, all six predicted expert values, recurrence and denominator guards are then equal. Exact values differ: f(.9)=2.173913043478261; g(.9)=2.07409456, a gap .09981848347826. P11/P31 are exact for f; T4 for g. Every deterministic *shared prediction* from those features alone has an absolute error at least half the gap (~.04990924) for at least one function by the triangle inequality. Appending algebraic transforms of the same coefficients cannot remove that ambiguity. Thus structural features may be useful inductive bias if a valid prior/shape assumption exists, but cannot identify missing higher-order shape universally. A denominator guard does not resolve this ambiguity.

## Reproducibility and interpretation

The fixed run completed in 4.55s, 1.56s training its eight gates, single-thread environment. Times exclude no derivative operations in this synthetic context because all jets are deliberately precomputed at equal budget; no timing superiority claim. RESULT.json contains all per-family metrics, oracle regret, fallback counts, and action selection counts. Use source plus lock exactly; do not interpret these synthetic functions as a circuit process distribution. The current evidence supports keeping fixed/guarded approximation methods and checking physically justified shape structure only when independently available, not adopting an additional neural router.

