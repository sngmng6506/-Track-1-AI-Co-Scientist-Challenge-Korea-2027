# Independent exact fixed A/B WAC composition-anchor transfer audit

## Result and decision
**Conditional observed ion-current prediction gain, but Gate 1 FAIL; no model promotion or further variant.** Independently implement the locked quadratic nominal composition head, WAC 27-feature depth residual with train-only residual scales and Ridge α=.1/no intercept, frozen intrinsic core, and seven legacy/direct endpoint-tail metrics. Load the existing immutable nominal offset checkpoint, no new carrier fit. A fixed-share comparator reproduced every old legacy held metric exactly (max abs 0 across 56 memberships). The primary worker's A/B aggregate independently agrees across 112 legacy values (88 bitwise, max abs 3.80e−16) and all 176 direct endpoint/tail values bitwise. No raw candidate or label outputs posted.

Eight locked folds (n/p × low/high/random/random_new), 640 train/160 held each, 1,280 repeated held memberships. Nominal 1,200 vs WAC 800 inputs per polarity exact geometry and ID overlap 0; WAC fold 8-D geometry/IDs disjoint; frozen masks before any WAC response parsing. Only nominal TRAIN composition labels enter the ALR share fit; WAC response reads are restricted to each 640-row fit and held parsed only after both predictions frozen in that cell. Held outcomes are provided simulator labels, not independent actual complementary FO3 or repeated same-geometry depth observations. Geometry nearest-neighbor support relative nominal LOO q90 count n729/800,p714/800; no filtering, clipping or extrapolation claim.

## Direct observed endpoints, per cell
Ion MARE is expressed as actual percentage (100× fraction), not relative gain percentage. Ioff log-MAE change expressed in micro-decade (10^-6 decade) and relative change where useful; positive means worse. Last columns indicate change direction of p95 absolute log Ion, p95 abs log Ioff, and p95 optimistic log Ioff.

|Cell|Ion MARE % A → B|Ioff log-MAE B−A (×10^-6 decade)|Ioff relative change %|Ion p95|Ioff p95|Ioff optimism p95|
|--|--:|--:|--:|--|--|--|
|n low|.065878 → .050311|+1.355864|+.531|↓|↑|↑|
|n high|.206612 → .113752|+5.967929|+2.418|↓|↑|↑|
|n random|.218255 → .056893|+4.371906|+1.701|↓|↑|↓|
|n random_new|.217925 → .057046|+1.798500|+.658|↓|↑|↓|
|p low|.112153 → .034353|−2.206091|−.790|↓|↑|↑|
|p high|.350849 → .239778|−9.576802|−3.349|↓|↓|↓|
|p random|.276322 → .044049|−2.056752|−.847|↓|↓|↓|
|p random_new|.277668 → .047326|+1.248860|+.490|↓|↓|↓|

Equal-cell Ion MARE: depth4 .183873%→.109549%, absolute change −.074325 percentage points (40.42% relative); hash4 .247543%→.051329%, −.196214 pp (79.27% relative). Both n/p depth separate relative improvements 39.79%/40.79%. Every cell improves Ion mean and p95 absolute log. The absolute errors were already small; this is not a 40–79% improvement in actual current/speed, only relative reduction in error. Companion Ioff errors depth4 .000266871→.000265756 decade (−.42% relative) but hash4 .000257088→.000258429 decade (+.52%). Some absolute Ioff deterioration is very small, still exceeds the exact predeclared nonincrease tolerance.

**Gate 1 FAIL**: Ioff mean nonincrease only 3/8 cells (Ion 8/8; joint means checks 11/16). Direct tails 16/24 overall: Ion p95 8/8, Ioff abs p95 3/8, Ioff optimism p95 5/8. No relaxation post-output even though the absolute adverse leakage error differences are small. All 56 prior legacy comparisons against archived restricted-B metrics and 40 B-v-A secondary proxy guards pass; independent worker scope does not reproduce direct CP/direct endpoint controls (main audit separately does), no overall claim of strongest estimator.

## Component pathway/invariants
Before depth correction original finalized Rs/Cside retained bitwise; first two components total×shares and third residual sum exactly equals original total in all 3,200 nominal triplet memberships across n/p and budgets; finite and positive. Other CP arrays unchanged bitwise before transform. After log−exp, zero-depth original aggregate closure max relative 4.33e−15; exactly zero learned residual at depth 0. Post-depth frozen Vt0/dibl/n/K exact A/B, Cint encoded difference 0. Both A depth triplet multipliers nonuniform across all 1,280 held memberships; post-depth A/B aggregate Rs and Cside changes therefore possible, unlike a post-finalization split redraw. Mean absolute relative A/B differences by cell: Rs .373–1.434%; Cside .385–1.225%. This establishes a pathway in the computational parameterization, not physical component causality.

Secondary proxy equal-cell depth4 Rs MARE .013275→.011275 (15.07% relative), Cside .013047→.009714 (25.56%); hash4 Rs .015419→.010170 (34.04%), Cside .014676→.008346 (43.13%); Cint unchanged. Ieff and self-polarity delay correspond to noisy reported CP-derived proxy, not actual inverter delay or official 15-context regret. Unlike an explanation-only share rearrangement after finalization, intervention occurred before each unchanged depth-residual refit. This explains why alignment can affect aggregate fit, not that it guarantees prospective true speed/safety. Do not adopt, no new candidate/optimizer, no actual official depth selection.

## Provenance
Independent audit.py, LOCK.md, aggregate.json, parity.json, run.log. Geometry/source masks and path/hash inventories are private in PRIVATE_*.json, not publishable. No CP arrays, candidate/geometry values, held prediction rows or WAC labels in aggregate/report. Existing checkpoints, sources and archives unchanged by checked hashes.
