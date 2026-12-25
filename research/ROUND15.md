# ASK2027 R15 — score/risk experiment, two fresh model-MC designs
Question: can a faster logic candidate retain a fixed stressed-leakage risk contract? R15 separately predeclared from R14 exploratory proxy frontier, not retrospective redefinition of R14 success. User emphasized blind robustness. Four-model deterministic screening (R8 physical, G7, R11 hybrid, R8 kernel), original variation unchanged, no hidden outcomes/true simulator labels or external submission. Root plus six workers. 
## Search and locked candidates
A: support P(any box exit)<=.75; triple/four worst delay<=6.60ps. B: support<=.35; delay<=6.85ps. Both stress p99 proxy<=2.4nA (20% below stressed leakage threshold3; not a measured guarantee). Old MC/baseline exclusion verified. Archived R14 rows eligible A8/B10 after dedup. Fresh direct pattern-poll 192/class, triple gate A77/B93; fastest6.461/6.568ps. Equal-budget DE/Ridge/ExtraTrees 192 per class/method, 1152 charged triple evals, A150/B219 gate rows (350 distinct by class), fastest A6.427 Ridge vs ET6.430 vs DE6.473, B6.544 Ridge vs ET6.560 vs DE6.606. Ridge best speed, ET most hits; not evidence of universal AI superiority. 
Merged 3840 rows; 565 triple gates before dedup; top8 distinct per class, all 16 passed kernel. Independent stable ranking replay, all historic-coordinate exclusion and cross-class distinction confirmed. Selected:
| class | four-model worst delay (ps) | stressed leakage (nA) | P(any out) | native prior distance |
|---|---:|---:|---:|---:|
| A | 6.427013 | 2.399668 | .747041 | .787485 |
| B | 6.547936 | 2.398764 | .339433 | .853972 |
Both near screening cap. Separate 336 deterministic model/polarity/axis cases passed physical numeric checks, no clipping, contact>10, exact sums. Off-domain widths 12.444nm A and 13.730nm B demonstrate no guarantee of actual accuracy. Both geometry/candidate hashes and independent audit locked before any simulation; initial Python script filename shadowed stdlib select; fixed only filename, no equations/gate changes.
## New model-MC outcome
2 candidates ×2 models ×1000 = 4000 total. No old geometry rerun; same seed across models within class, distinct seeds A315401/B315402. One-sided CP bound alpha=.0125 (four potential cells) <=.01; at most 3 stressed exceedances in each model required. Raw arrays saved.
| class/model | p99 delay ps | raw p99 leak nA | stressed p99 leak nA | exceed >3 stressed nA | CP upper |
|---|---:|---:|---:|---:|---:|
| A physical | 6.308404 | 1.977552 | 2.581858 | 7 | .015558 |
| A G7 | 6.262940 | 1.937370 | 2.529397 | 7 | .015558 |
| B physical | 6.505850 | 2.878566 | 3.758207 | 15 | .026122 |
| B G7 | 6.463584 | 2.898122 | 3.783738 | 15 | .026122 |
Worst delay A6.308 vs old6.646 (improvement .338ps), B6.506 vs old7.005 (.499ps); both pass >=.10ps speed target. G7 like-for-like model improves, different geometry and seed. **All four leakage guards fail; zero adoption.** A stressed p99 below 3 does not itself bound exceedance rate <=1% with confidence. B stressed p99 also exceeds3. Raw empirical p99 <3 in all four (would appear official-compliant in these selected model simulations), but unknown official hidden truth and confirmed risk-contract failure; no promotion, no fallback/repeat. Keep frozen six CSV option R11.
## Mechanism: tail risk is not just extrapolation
Geometry-only seed/order replay of original MC (no new circuit eval; raw historical geometry not archived, alignment inferred from code). A inside 268/outside732/deep245; exceedances inside4/outside3/deep2. B inside625/outside375/deep65; exceedances inside11/outside4/deep1. Both models' exceedance masks match within class common random numbers (not independent draws across models). Contact failures none. In A/B, Lg>upper bound occurred 490/272 times with zero exceedances; short Lg<-2σ appears in 5/7 and 11/15 exceedances, Tsh>+1σ in 6/7 and 11/15. Joint short-Lg/thick-Tsh corner A4/5 and B7/7 exceed, respectively (posthoc cutoffs, not independent evidence). Thus generic geometry out-of-range flag is not a faithful proxy for leakage risk.
Stored raw tail: A G7 median .205→.277nA, 997th order 1.532→2.896nA; B .154→.240, 997th 1.227→4.206nA. B relative extreme-tail stretch 7.95→17.51: both typical leakage and nonlinear tail increase. Old/new seeds differ. Fixed risk count requires at most 3 exceedances; simple p99 alone insufficient even when below3.
## Curvature diagnostic (posthoc fixed deterministic stencil, no new MC)
Fixed six independent σ axes, h=.1σ Hessian plus exact previous finite difference, 340 deterministic model locations. Exact quadratic-normal CDF based on second order log-leak expansion: stressed p99 old linear → quadratic → stored model-MC:
| class/model | linear | quadratic | stored MC |
|---|---:|---:|---:|
| A physical | 2.3997 | 2.7153 | 2.5819 |
| A G7 | 2.2870 | 2.7295 | 2.5294 |
| B physical | 2.3988 | 2.7340 | 3.7582 |
| B G7 | 2.3473 | 2.7852 | 3.7837 |
First-order predicted exceedance probabilities .385–.488%; quadratic .741–.816%; actual model sample .7% A, 1.5% B. Curvature partly explains bias, not sufficient for B. The mixture of two independent threshold-sensitive off-currents contributes much of Hessian trace (65–80% in local decomposition). No new acceptance claim. Next meaningful direction: risk contract directly on leakage tail, and deterministic nonlinear risk approximation qualified against previously stored draws; avoid treating first-order p99 as certificate. Existing R11 stays.
## Audit and follow-up safeguards
Raw arrays independently replayed via binomial inversion and order statistics; CP and outcome metadata match, adoption zero. Both R15 new geometries permanently appended to round15_audit/task4_exclusion_through_R15.csv (24 tested/reference, 1332 starter possibilities, serialized archived options), preserving old inventory. Both rejected, no fallback.
## Risk-contract power, practical implication
For 1000 independent model draws and max3 exceedances, pass probability is Binomial CDF(3;1000,p). At actual p=.003 it is .6472, at .005 .2643, at .0075 .0585, at .01 .0101. For 90% per-cell pass probability, true model p must be approximately .001746; for 90% joint across four potential cells using union bound, p≈.001091 per cell suffices (conditional on independent within-cell draws, no independence between cells needed). This is a design power calculation for the stated MC contract, not a claim we know true p. It clarifies why merely optimizing predicted p99 just under the cap is unreliable; future screening should target risk on the order of 0.1%–0.2% rather than approaching a 1% boundary, with exact validation unchanged.
