# Score-facing intermediate area: separate official raw and engineering stress (26 Dec 2026)

User requested performance-oriented reassessment after previous strict gate failure. Official starter README section 6 specifies Task5 both mean-minus-six-SD margins ≥0 and median read≥30µA, area minimization, best of five candidates, violations zero, endpoints 0%/5% area savings→0/100 points. Intermediate scoring formula unspecified; recomputed by hidden official simulator, not prediction columns. Old internal area≥2.5%, 8mV/8mV/31µA, all-mode guard is not official and remains unchanged. This separate exploration tests official-shaped raw metrics conditional on the preferred residual and marginal p95 sensitivity models. Naive+geometry retained as separate stress; no guard deletion or deployment.

Held 160 groups ×40, eight-fold Task3 variance comparison favors geometry-residual fitting MARE9.298% vs naive+geometry16.598%, all eight. Under stipulated additive geometry+local variance law the naive fit includes the weighted projection of geometry variance because it fits total variance before separately adding geometry; not necessarily identical geometry term per row and not proof of actual circuit distribution. Starter README notes baseline Pelgrom coefficient overestimation. Marginal p95 from bootstrap is not a calibrated joint CI, and neither naive nor p95 is a certified worst-case for nonlinear circuits. [Independent policy audit](../dot_followup_20261225/sram_avt_guard_policy_audit_20261226/REPORT.md).

Four fixed intermediate area levels 1.5,1.75,2.0,2.25% plus original anchors 1.25 and2.5 on same five old controls. PG-only intervention, all other knobs and role widths unchanged, frozen nominal checkpoint. All 30 nominal legal/all-role supported. Fresh four 2000-draw tapes per three modes; all 360 calls/720,000 memberships valid, same RNG/tape and vm invariant, mean write-root closure ≤1.735e−18V (independent recount). Full residual and marginal p95 primary, naive stress separate.

|Saving|Residual raw all4|p95 raw all4|Both primary raw all8|Both primary strict all8|All3 raw & strict all12|
|---:|---:|---:|---:|---:|---:|
|1.25%|5|5|5|2|0|
|1.50%|5|5|5|0|0|
|1.75%|5|4|4|0|0|
|2.00%|5|2|2|0|0|
|2.25%|3|0|0|0|0|
|2.50%|1|0|0|0|0|

At 2% full residual WM6 +2.430 to +9.425mV, p95 −4.014 to +4.419mV across 20 calls. Full residual raw20/20, p95 raw10/20. 2% mean WM6 gain over 2.5 anchor +6.099/+6.237mV, read margin−1.376/−1.377mV, median current+.329µA. Naive raw zero across all conditions. This supports model-conditional raw frontier at 2% tested area level; if scoring were linear and actual hidden constraints were met, 40 points, not an established score. No tested cell satisfies original strict whole guard. No new width levels or candidate promotion; a separate frozen, distinct-geometry portfolio from existing rows may be confirmed using fresh tapes and never substituted afterward.

[Lock and report](../dot_followup_20261225/sram_pg_intermediate_area_20261226/REPORT.md), [source](../dot_followup_20261225/sram_pg_intermediate_area_20261226/pg_intermediate.py), [aggregate](../dot_followup_20261225/sram_pg_intermediate_area_20261226/public_summary.json), [independent recount](../dot_followup_20261225/sram_avt_guard_policy_audit_20261226/intermediate_public_safe.json). No private geometry, row scores, data-linked hashes, weights or raw arrays. Source requires authorized starter kit and prior private frozen checkpoint. No hidden evaluation, safety, score or submitted artifact.
