# Historical Task1 fixed OOF endpoint handoff — private interpretation use

Reproduce rather than invent a new model: same prior B, B_RBF, offset_cubic and offset_RBF four arms in original fivefold ID hash split per polarity and exact fixed training recipe. Offset_cubic rerun only for all archived comparisons. Existing 1200 n/p supplied nominal TRAIN rows, not fresh independent hidden validation. Held geometry-only predictor interface: all scaling, recovered labels, regression and KRR training per fold use respective 960 TRAIN rows; 240 held rows, exact ID and 8-D geometry disjointness, unique 2400 held (type,design_id) pairs. Source/lock hashes and original archives verified and inputs unchanged. No new optimizer, threshold/guard, model selection, candidate or submission.

**Archived replay:** all 308 numeric float memberships across 10 cell and pooled exact four-arm metrics/diagnostics bitwise match archived values, max absolute diff 0. All 1154 nonfloating metrics/counts/gates/dictionary fields checked exact (count is leaf comparison memberships). Preceding baseline archive metric parity max 0. All four prior offset comparisons retain their archived 80/80 gate counts. This is deterministic historical replay, not additional evidence of physical truth/safety, independent source or score.

Only after these checks, create private handoff table 2400 rows ×21 columns, exact type/design_id/fold keyed alignment and original n/p fold order. Existing observed curves and corresponding OOF predictions stored only for six endpoint fields for B_RBF and offset_RBF:
- logIoff (logId at Vg=0,Vd=.65, log10 A).
- logIon (logId at Vg=.65,Vd=.65, log10 A).
- Ion_A = exact Id–Vd raw full gate full drain sample Id_vg0.65_vd0.650 (A), not extracted current or exponent replacement.
- Id_lowgate_A = exact supplied raw Id_vg0.325_vd0.650 (A), not Ieff interpolation.
- Cgg_F = supplied Cgg at Vg=.65,Vd=0 (F), not exact circuit load.
- Vtsat_V = provided observed Vtsat and existing decoded predicted Vt0−VDD×dibl (V), finite signed allowed. This auxiliary coordinate not part of official 58-point curve score.

True/pred endpoint labels in the private file are aligned and no raw coordinate/component or full curve arrays are saved. All nonlog current/cap fields finite positive; actual and predicted log, signed Vtsat finite. Exact float64 roundtrip in 17-digit CSV serialization. Private hash/key-fold manifest retains actual endpoint file identity and source digests; row-level file and manifest are never to be published. Downstream interpretation workers can independently join original authorized geometry/labels and reproduce every fold before assessing observed vs predicted marginal or adjusted association structure. Such evidence remains observational/OOF predictive fidelity; not a causal isolated step, same-leak FO3, or assurance of actual design optimum.

Artifacts share-safe aggregate/report/source+lock separated from PRIVATE_HELD_ENDPOINTS_NOT_SUBMISSION.csv and PRIVATE_HANDOFF_MANIFEST.json. No new nominal variant, unblinded scorer, MC, circuit optimization or candidate/guard change.
