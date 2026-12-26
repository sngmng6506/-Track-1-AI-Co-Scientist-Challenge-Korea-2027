# Exact finite-set Pareto selection — archived Task4 and Task5 tradeoffs (2026-12-26)

**Verdict: robust multiobjective selection is meaningful as a design procedure, but no demonstrated prospective score advantage.** No new MC/helper/simulation calls, no fitted predictor, no new geometry/width, no candidate promotion or submission. All old strict gates remain unchanged. This experiment asks whether exact *set-level* objective optimization beats the original individual-best selection on cost, feasibility and hypothetical headroom. This is not an algorithm for generating additional training labels. Previously recorded model-dependent observations only.

## Method
Fixed protocol in LOCK.md before numerical selection. All eligible complete five-member sets enumerated; retain each candidate that can complement a set, **not** filter individual points by an aggregate Pareto front. For each set, on a common tape and each primary stress level, evaluate a candidate’s joint feasibility across both carriers (Task4) or preferred AVT scenarios (Task5), then best among these feasible set members. Compare worst over training tapes, coverage, headroom and mean as separate objectives; report number of distinct nondominated vectors, choose an explicitly prioritized lexicographic point. This is exact **finite-bank set optimization**, not an evolutionary geometry search or trained AI model. Different lexicographic priorities produce different defensible policies. Comparator uses identical budget/library/cardinality/geometry constraint, maximizes sum of individual speed or area. The population is not a random sample of true physical designs. Model-based stress factors are **hypothetical**, not calibrated error bounds or actual probabilities.

## Task5 exact development Pareto
All 30 old geometry-by-area rows are nominal supported by historical checks. 16 meet both preferred raw modes on all four development tapes (8 memberships). Choose exactly one arm each from five distinct base geometries; 288 combinations, 48 distinct objective vectors, 5 nondominated. The old max-area policy is reconstructed exactly by the independent simple objective. Manual reserve was previously frozen on these development records and is shown separately, without feeding the optimizer. Selection frozen before reading the H5h held-candidate membership. For each stress row, numbers are best remaining area savings (%) on the four development tapes; 0 means no candidate passes (not a successful zero-area design).

| Development diagnostic | Simple max-area | Exact Pareto | Existing manual reserve |
|---|---|---|---|
| Raw (0mV/0µA loss) | 2,2,2,2 | 1.75,1.75,1.75,1.75 | 1.75,1.75,1.75,1.75 |
| Both margins −4mV, read −1µA | 0,0,0,2 | 1.75,1.75,1.75,1.75 | 1.5,1.5,1.5,1.75 |
| Both margins −8mV, read −1µA | 0,0,0,0 | 1.25,1.25,1.25,1.25 | 1.25,1.25,1.25,1.5 |
| Common margin-loss ceiling at modeled read >=30µA (mV) | 3.27746 | 8.80758 | 10.38138 |
| Old strict full pass count | 0 | 0 | 0 |

The five exact nondominated **set-level** objective vectors are below (first three, fifth and sixth columns in area-saving %, slack in mV; higher is better). No candidate coordinates/identities attached. This table makes the multiobjective design tradeoff explicit, rather than showing only a scalar score:

| Worst moderate area | Worst heavy area | Worst raw area | Common margin slack | Mean moderate area | Mean raw area |
|---:|---:|---:|---:|---:|---:|
| 1.50 | 1.25 | 1.75 | 10.38138 | 1.5625 | 1.75 |
| 1.50 | 1.25 | 2.00 | 8.80758 | 1.6250 | 2.00 |
| 1.50 | 1.25 | 2.00 | 10.38138 | 1.5000 | 2.00 |
| 1.75 | 0.00 | 2.00 | 7.73961 | 1.7500 | 2.00 |
| **1.75** | **1.25** | **1.75** | **8.80758** | **1.7500** | **1.75** |

Last row chosen by the prelocked lexicographic preference, not by any held results. Row four retains the raw 2% target but loses the heavy-stress coverage; rows two/three prefer raw 2% and moderate 1.5%. These alternative nondominated vectors are only development diagnostics and were not used to change the selection or form submission candidates.

Pareto point sacrifices 0.25pp in raw modeled area vs simple baseline, improves moderate hypothetical robust best area vs manual reserve (worst 1.50→1.75%), but loses 1.5738mV slack vs manual reserve and loses mean heavy-stress area. This is the tradeoff; maximizing a single headroom number is not necessarily best for score-facing robust area. Both these methods intentionally optimize model-relative evidence; neither shows actual safety.

**Full held evaluation unavailable**: Pareto selected 3/5 rows shared with baseline or manual reserve (3 each), with only 3/5 exact rows in the union of H5h held candidates. No partial score, replacement, unobserved value imputation, or extra simulation. The existing H5h comparison remains unchanged, not a test of this algorithm. As a weaker check, leave one H5f development tape out, rederive the two selectors with the three training tapes, evaluate one remaining tape. Aggregate of these retrospective folds: raw 1.75 vs 2 on each, moderate stress 1.75 vs [0,0,0,2], heavy 1.25 vs [0,0,0,0]. Same Pareto tradeoff, **not an independent bank**, no claims about future candidates. Exact selected identities only in private locks.

## Task4 H4j retrospective LOTO
H4j 12 previously fixed arms (two base geometries); choose five distinct arms, at least one of each base geometry. Same raw-legal subset eligibility for both methods in training; 780 feasible sets per each of four folds. Pareto vector counts 1,3,1,3 after exact deduplication, never mix separate H4k's five-row bank. Three training tapes, one held tape per fold; both the simple sum-worst-carrier-gain selector and multiobjective selector are reselected at each fold. F1/F2 uniform leakage multipliers correspond to prior hypothetical scenarios only; within one tape use same candidate for both carriers. Model gain is minimum paired reference-relative improvement across the two carriers; missing eligible candidate => no gain reported. Pooled retrospective LOTO summary:

| Condition | Simple coverage / worst best gain / mean among covered | Pareto coverage / worst best gain / mean among covered |
|---|---|---|
| Raw | 4/4 / 18.29381% / 18.71665% | 4/4 / 17.87683% / 18.42430% |
| F1 1.2204 | 4/4 / 17.57723% / 17.96946% | 4/4 / 17.57723% / 17.82179% |
| F2 1.249375… | 3/4 / *no all-tape result* / 17.96186% | 4/4 / 4.57140% / 14.35779% |

F2 individual held-fold best gains simple [none,18.46754,17.29017,18.12787]%, Pareto [4.57140,17.87683,16.85505,18.12787]%. The extra feasible tape is bought by a substantial speed concession on that tape and mean raw gain decreases by 0.29236pp. Means conditional on covered tapes across different sets are not directly comparable when coverage differs; worst-tape no-pass is not a numeric zero. This is a retrospective decision-rule diagnostic: training tapes overlap, different selected sets across folds, archive already used in prior work, no new candidate bank or fixed new design evidence; all old strict gates 0. The old H4k bank contains only five frozen members, not enough for alternative five-slot subset selection with held completeness; never pool it.

## Decision
Pareto-aware set selection exposes a concrete score-vs-robustness tradeoff unavailable from ranking individuals. It does **not** yet demonstrate higher official score or a superior adopted policy vs existing reserve/diverse portfolios. Keep previous Task4 and Task5 artifacts and strict criteria, no new candidates, no repeated seed/dose sweeps. Adaptive constrained multiobjective geometry optimization is a separate hypothesis requiring budget-matched baseline and truly held evaluation; these static results can help choose objectives, not substitute for that experiment. The actual independent circuit scorer, model discrepancy factors, and physical safety remain unknown. Reproduce with `python audit.py /path/to/authorized/track1_private /path/to/private/new_or_existing_output_dir`; the script creates only private identity locks and emits aggregate-safe JSON. Parent integration may publish source/LOCK/report/aggregate only, never private locks.
