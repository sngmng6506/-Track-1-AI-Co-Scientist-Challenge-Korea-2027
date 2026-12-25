# Physically realizable leakage coordinate — fixed development study (2026-12-25)
Continues [direct leakage coordinate](DOT_PRACTICAL_LEAKAGE_COORDINATE_2026_12_25.md). Not a blind test, not silicon/official score, not R11 comparison, no new MC or candidate promotion. Preserve previous outcomes. Locked two candidates before evaluation, [plan](../dot_followup_20261225/bounded/PLAN_LOCK.md). A learns logistic-normalized log leakage within the predicted six-coordinate physical range; B instead uses a near-identity smooth interval map tau=.1 decade, learns its inverse-transformed observed training response. Train endpoints from recovered training CPs, held endpoints from predicted other six CPs. No held label leakage, no clipping, no saturation substitution, same cubic ridge and six views.

## Fixed six-view curve results
All 1,177 held row-view memberships valid (overlapping views). Against direct unbounded reference, A fails every one of the 18 IV/CV/p95 noninferiority checks; B passes all 18 plus 6 validity checks, and 20/20 original anchor curve checks. Two independent inverses (kit bisection vs intrinsic-q inverse) agree within 1.2e-8 aggregate, and separate parent replays agree. B selected by locked criterion because A fails.

| View | Cubic anchor IV | Direct IV | A IV | B IV |
|---|---:|---:|---:|---:|
| n lowW |.106830|.017419|.121255|.017366|
| n joint |.049289|.018155|.054956|.018071|
| n random |.072574|.011174|.083325|.011140|
| p lowW |.108270|.016293|.126083|.016264|
| p joint |.058654|.016555|.064542|.016513|
| p random |.098500|.014137|.113337|.014113|

B ratio to direct IV .99537–.99830, CV .99432–.99877, p95 off .99658–1.00002. All six other physical coordinates retained. B's practically significant result is preservation of direct learning accuracy, **not** tiny additional nominal metric improvement. Logistic A demonstrates feasibility alone can erase advantage. [A source](../dot_followup_20261225/bounded/logistic_pilot.py), [B source](../dot_followup_20261225/bounded/smooth_pilot.py).

## Device-level decision diagnostic
A continuum false 2.55191% (cubic 2.24161%), safe-opt 86.40324% (87.21790%), regret .13556% (.11612%), gate fail. B 50/54 optimal; 4 correct abstentions; no false/missed at grid. Continuous equal-view measure B safe-opt 93.151452%, false .955981%, missed .0117016% (n joint .0702095%, anchor zero), conditional regret .0131259%. All false masses decrease vs original cubic; strict no increased miss gate nevertheless fails. Preserve previous no-adoption guard. A separate posthoc diagnostic of fallback-only-if-no-eligible-selected could remove missed mass but adds one discrete false selection; not prospectively validated and not adopted. This is threshold sensitivity on repeated provided finite pools, not risk probability.

## Circuit adapter and bracket-only reachability
All-data [adapter](../dot_followup_20261225/practical/smooth_leakage_circuit_model.py) retains same six outputs; new train B IV n=.00954969,p=.01003754 (not holdout); all 2,400 training shapes strict and finite. Independent check other-six bitwise equal and shift after nominal inversion; max closure 5.33e-14 decade, roundtrip 1.78e-15. Scalar/broadcast and additive Vt sanity passed. Disable neither process variation nor guards. Previous exact 34 R19 nominal sample inaccessible and not claimed reproduced.

Frozen Task4 input reachability only: 125 process-legal original Sobol shapes ×17 Vth0 grid×256 nodes per polarity. Old direct unbounded n=156/544000 invalid, p=182/544000 invalid. B **zero** high, low, endpoint equality, nonfinite or strict log interval invalid over 1,088,000 perturbed input memberships plus 4,250 nominal input memberships. Closest upper log interval margin n .00113249, p .00056016 decades; relative current margin .00260427/.00128897. This is deterministic target-bracket reachability, **not zero probability of failure, not all possible perturbations**, not evidence that speed or p99 risk passes. Conditional solver under same old locked protocol and 240s cap is separate; report after completion rather than infer from this check.

## Fixed Task3 variance group-held compatibility
Same 4 folds each polarity, 20 held/60 calibration groups, 1,180 nominal rows per fold with held ID+geometry excluded; supplied sampled-40 SDs only. Same independent LS; no tuning/no additional MC. B 5120 deterministic inversions zero invalid; separate parent replay matches exactly. Pooled MARE old .09603215, unbounded .09294051, B .09293860; RMSE 3.122155/3.049862/3.049800mV. Per polarity n B .09451722, 2.911206mV; p .09135998, 3.182363mV. Fixed 1% noninferiority PASS both polarities, 5% MARE superiority gate FAIL. B roughly matches direct model, no incremental accuracy claim. [Reproduction](../dot_followup_20261225/practical/task3_smooth_replay.py).

## Scope and prior art
Constrained sigmoid/physics parameterization not itself new: [Chavez et al. 2023](https://doi.org/10.1016/j.sse.2023.108766), [HardNet 2026](https://arxiv.org/abs/2410.10807), and previously cited FoM extraction/DTCO papers. The concrete contribution is the engineering tradeoff between two observable parameterizations, nominal accuracy and physical-model reachability under precisely frozen perturbation inputs. Doesn't prove physical validity beyond assumed compact model, silicon feasibility, or actual contest objective advantage.

## Frozen Task4 conditional solver completed — practical gate FAIL
Identical shape/grid, stress, p threshold, 256 selection nodes and independent 1024 validation nodes. 140.354s solver, 142.252s wall, 29 risk calls, all 125 process-legal shapes risk/delay monotone, 49 bracketed roots (all 49 coarse pass), **0/49 independent 1024-node pass**. Max absolute coarse/fine discrepancy .001280586 probability (0.12806 percentage points). No stable supported/speed-pass candidate in either class A/B. The direct unbounded model had aborted at first batch, so B repairs its domain failure and completes solver. It does not repair the previous integration power/precision limitation or establish circuit speed gains. Prior cubic also 49 coarse/0 fine. No QMC guard relaxation, MC or geometry change. Task5 B replay not completed (exact old standalone source transfer unresolved; prior unbounded 0/480); no SRAM improvement claims.

## Additional input-defined geometry held views (separate lock, not blind)
[New two-view lock](../dot_followup_20261225/bounded/ADDITIONAL_VIEWS_LOCK.md) before scoring and [reproduction](../dot_followup_20261225/bounded/additional_views.py). Two opposite input geometry views per polarity: high width q80+, opposing joint Lg q70+ & Tsh q30−. Total 696 overlapping held row-view memberships (240+109 n; 240+107 p). Same cubic model/α=.1/B τ=.1; all four curve gates pass (B/direct ratios .99438–.99874 on IV/CV/p95) and zero invalid. Separate analytic q inverse and root kit bisection agree to <1e−8 on aggregate IV.
| View | Cubic IV | B IV | Reduction |
|---|---:|---:|---:|
| n highW | .073828 | .013547 | 81.65% |
| n opposite joint | .299851 | .034598 | 88.46% |
| p highW | .075783 | .013680 | 81.95% |
| p opposite joint | .347174 | .038654 | 88.87% |

Grid 33 optimal+3 suboptimal→36 optimal. Mean continuous threshold false 5.38947→.911705%, safe optimal 85.33970→97.65174%, missed 0→0, conditional regret .175522→.021284%. Per-view false and missed do not increase; all decision guards pass in these four *additional* views. Effective fallback never selects an alternate candidate. Original six-view strict decision gate remains failed, these views do not replace or override it. Same supplied data used earlier, not independent confirmation, no new official metrics. This nevertheless supports robust nominal curve behavior in more geometry directions.

## Decision
B is the leading locally validated **nominal device** model candidate among this Dot's variants, with constraint-preserving extrapolation reachability on the frozen perturbations. R11/R19 still frozen. No candidate nomination from Task4, no new MC, no claim of hidden accuracy or circuit score advantage. Practical priority shifts from model reconstruction/physical inversion to valid tail-risk estimation under finite budget and direct comparison with exact R11 histories; do not keep redoing the same conditional QMC search.

[Bracket-only reproduction](../dot_followup_20261225/practical/smooth_bracket_diagnostic.py): separate parent rerun reproduced all 1,092,250 rows and exact endpoint gap statistics. [Conditional replay wrapper](../dot_followup_20261225/practical/smooth_conditional_replay.py): original locked solver unchanged, 240s external cap; adapter and solver SHA recorded on run. No raw outputs in public files.
