# Existing boundary views: auxiliary component-fraction validation

**Strong positive explanation-label fit versus the old fixed mean fractions; no demonstrated curve, circuit, material or safety improvement.** Same independently precommitted ALR degree-2 Ridge alpha=1 head as primary 5-fold nominal study, fixed linear diagnostic and train arithmetic mean shares. Scoped prior R25 raw-CP regression, mean shares in seven-coordinate recovery, WAC depth models and adjusted observed component accounting are different questions. Use only six positive reported/extracted noisy CP components and eight geometry inputs from existing nominal TRAIN. No frozen nominal carrier refit, curve calculation, CP total prediction, candidate, new split, WAC/MC/QMC or hidden scoring.

The two pre-existing panels have exact split count/geometry separation parity with prior archived `vt_offset_repro.masks`: Lg×Tis corners eight polarity-view cells (434 n +439 p memberships), ksp/Tsp marginal tails eight cells (960 n +960 p memberships). **2793 held memberships** in 16 views. Within corner panel n434/p439 unique, spacer panel n763/p780 unique; views across panels overlap and are not independent validation samples. All held data retained; no invalids, threshold retuning or clipping. Input-only support: corner any-axis train min/max escape 0–2.97%, held standardized-log-geometry nearest-neighbor distance above train LOO q90 18.75–58.93%; spacer every held row outside train min/max on at least one axis (100% by construction), NN above train q90 25–70.83%. These are diagnostics, not risk estimates.

## Reported component fraction error, pooled by fixed panel/polarity/budget
MAF is mean absolute fraction error in percentage points across all held row×3 components; pooled membership accounting. Values use actual reported labels, not ground-truth physical split or output predictions from a carrier.

|Panel|Pol|Budget|Fixed mean MAF pp|Linear ALR|Quadratic ALR|Quadratic reduction|
|--|--|--|--:|--:|--:|--:|
|Lg×Tis|n|R|3.1839|.3849|.2880|90.95%|
|Lg×Tis|n|C|5.2927|.3805|.3876|92.68%|
|Lg×Tis|p|R|3.6091|.3921|.2973|91.76%|
|Lg×Tis|p|C|4.8912|.3851|.3912|92.00%|
|ksp/Tsp|n|R|3.4992|.5444|.3041|91.31%|
|ksp/Tsp|n|C|5.0346|.3721|.3778|92.50%|
|ksp/Tsp|p|R|3.9793|.5587|.3250|91.83%|
|ksp/Tsp|p|C|4.9155|.3819|.3915|92.04%|

All **8/8 prelocked pooled >=20% reduction** and **32/32 view-by-budget <=1.01 fixed-share** comparisons pass. Worst view-level reduction still 89.8566% (n Lg-high/Tis-high R). Combined weighted memberships descriptive n R 91.21%, n C 92.55%, p R 91.81%, p C 92.03%. Across pooled panel cells quadratic p95 row mean fraction absolute error .6441–.9761 pp (fixed 6.7112–11.0242 pp), Aitchison L2 .0258–.0284 (fixed .2684–.4251).

**Negative/limits and error tails:** degree-1 beats degree-2 on all four C panel/pol pooled comparisons and 13/16 individual C views (largest quadratic relative MAF deterioration 6.197%). Degree-2 wins 16/16 R comparisons (weakest 17.37% improvement versus linear). The originally fixed primary head remains quadratic; do not tune or select a new head from these comparisons. Across 32 quadratic view-budget cells max MAF .428252 pp, max per-cell p95 row mean abs 1.027109 pp, max per-component mean abs .578107 pp. Maximum single-row individual component absolute discrepancy 3.268077 pp; max row mean abs 2.178718 pp (both n spacer Tsp-low R, no row ID/data stored). These are finite supplied-label discrepancies, not a uniform population bound. 

Independent direct re-evaluation with the primary agent's `head.py` exact feature, fit_then_predict and scores functions reproduced all 96 method×fixed-view×budget metric groups. Max absolute differences: MAF 3.55e−15 pp, p95 8.88e−15 pp, per-component MAE 7.33e−15 pp, Aitchison 1.80e−16; no gate change. The two implementations differ only in algebraically equivalent normalization before ALR or row grouping/summation. Sources/lock and full aggregate retained privately. No original carrier changed.

**Practical interpretation:** geometry-specific reported-component allocation is much more accurate than the existing constant shares even on these reused boundary stress masks. But the given compact curves/circuit helpers depend on aggregate Rs/Cside, so recovering noisy reported allocation does not independently identify the physical constituent parameters or improve the deterministic total-based task objective. It is an explanation-only auxiliary capability, not grounds for nominal head or candidate adoption, final task score or actual device/circuit safety. Stop model variants/search; retain descriptive results/limits.

