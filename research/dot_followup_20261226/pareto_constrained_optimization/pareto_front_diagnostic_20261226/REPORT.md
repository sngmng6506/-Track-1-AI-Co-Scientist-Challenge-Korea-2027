# Archived finite Pareto front and scalarization diagnostic — 2026-12-26

**Scope:** user's Pareto question; this is retrospective arithmetic only on previously locked archives, not a new search or candidate selection. H4j 12 fixed arms (both frozen carriers, same four 2,000-draw tapes; 96 candidate memberships, excluding references); H5h union7 (three frozen AVT modes × four paired tapes, 84 memberships). No H4k or other bank mixing, new model/helper calls, official scoring, physical safety, or adoption. Existing strict guards/R11/R19/R4 untouched. Candidate identities, coordinates, vectors and digests not emitted.

## Why Pareto matters, and why constraints still matter

For Task4 (inverter logic), each design's two minimized objectives are its worst archived p99 delay and its worst archived p99 leakage over the same eight memberships. Taking separate worst metrics gives a conservative **model-relative vector**, not a single realized tape. Geometry box-exit fraction is a third optional diagnostic objective, not a failure probability. For Task5 (SRAM), maximize fixed area saving and the minimum read/write six-sigma margins (RM6,WM6) and median Iread over the same preferred-mode tapes. A design dominates another only if all objective preferences are non-worse and at least one strictly better. Hard feasibility is assessed separately: model raw Task4 leak<=3nA, Task5 RM6/WM6>=0 and Iread>=30uA across the declared tapes; old conservative QMC/circuit/area guard separate. The actual hidden scorer and real law remain unknown.

## Finite-archive results

| Fixed archive/view | Feasible rows | Nondominated | Recovered by normalized weighted sum |
|---|---:|---:|---:|
| Task4, delay/leak, raw all-eight | 12/12 | 8 | 3/8 |
| Task4, delay/leak, hypothetical F1 all-eight | 6/12 | 5 | 3/5 |
| Task4, delay/leak, hypothetical F2 all-eight | 5/12 | 4 | 3/4 |
| Task4, delay/leak/box exit, raw all-eight | 12/12 | 12 | 9/12 |
| Task4, delay/leak/box exit, hypothetical F1 | 6/12 | 6 | 5/6 |
| Task4, delay/leak/box exit, hypothetical F2 | 5/12 | 5 | 5/5 |
| Task5, area/RM6/WM6/Iread, all primary rows | 7/7 | 6 | 5/6 |
| Task5, area/RM6/WM6/Iread, primary raw all-eight | 2/7 | 2 | 2/2 |
| Task5, all modes raw all12 | 0/7 | 0 | — |

F1/F2 are only previous hypothetical leakage scaling scenarios (not measured calibration). Old strict joint passes zero in both banks. The 19/171/969 strictly positive integer weight combinations for 2/3/4 objectives respectively have total 20 and are normalized to sum one; all objectives are min-max scaled using the *full* declared observed view before feasibility filtering. Counts include all tied grid minimizers within 1e-12, do not imply impossibility for other continuous weights. On the main logic two-objective and SRAM four-objective full views, equal raw-unit weights and equal normalized weights have **disjoint** minimizers. Scale arbitrary values visibly affect weighted decisions; this is a motivation for nondominated search, not a performance benchmark. Both separate logic carriers also produce 8 nondominated/3 grid-covered on delay/leak raw.

Task4, 66 unordered candidate pairs: delay/leak conflict 52, concordant 14; delay/box-exit conflict 36, concordant 0, ties 30. Worst-model delay spans 6.40991–7.55187ps, leakage 1.01515–2.80225nA, box-exit .3255–.7210. Including the support/domain diagnostic turns 8/12 into 12/12 nondominated: adding objectives can **weaken selection pressure**. Hence do not promote every support diagnostic to a coequal objective without a predeclared practical reason.

Task5, 21 unordered candidate pairs (preferred full residual+upper p95): area vs WM6 conflict 14, concordant 4, ties 3; RM6 vs WM6 conflict 15/21; RM6 vs read current 15/21; WM6 vs read current only 6/21 (15 concordant). Worst-model margins/current over the primary bank: RM6 41.90–49.80mV, WM6 −4.26 to +7.01mV, Iread 39.23–52.69uA, area savings 1.25–2%. Thus WM6 is the sole raw feasibility bottleneck in this small bank, with RM/current slack (not a guarantee at other designs). Full-residual mode alone raw 7/7; upper p95 raw 2/7; kit-area raw 0/7. All-mode WM6 ranges wholly negative (−23.35 to −9.51mV). All mode sensitivity and old admission intact.

**Practical implication:** strong finite observed conflicts support testing Pareto methods versus simple budget-matched search. They do not demonstrate optimizer superiority. Feasibility-first selection should prevent infeasible/front-heavy variants from looking better just through a larger front. Score objective, robust scenario margin, and input support can be kept distinct; for SRAM the observed binding write margin may be a better secondary objective than tracking all nonbinding metrics equally. No claim on global true feasible frontier; old candidate portfolios not edited. Remain faithful to user focus: meaningful score-facing held validation rather than a prettier Pareto chart.

Replay `python track1_private/pareto_front_diagnostic_20261226/audit.py` in the original authorized workspace. Verified same-tape identities and complete 96/84 memberships, Task4 worst extrema against each saved summary; output aggregate only. Source includes synthetic front regression (three nondominated, two weighted-covered). Corrected box-exit parsing from count to count/2000 before first successful diagnostic, no thresholds/weight grid changed. The resulting JSON has no exact candidate IDs, coordinates, rows, or private digests.
