# Logic/SRAM support-first publication check (2026-12-26)

Independent read-only-style audit of generated artifacts and source; no duplicate fitting, search, MC, hidden evaluator, or promotion. Python AST/in-memory compile PASS for 11 source scripts across the eight folders; JSON parse PASS. Recorded source and lock SHA values match local source for all applicable aggregates. These checks validate software/package integrity, not physical truth or score.

## Safe publication list (relative to dot_followup_20261225)
- logic_supported_pool: LOCK.md, supported_pool.py, aggregate.json.
- logic_supported_search: LOCK.md, search.py, aggregate.json, REPORT.md.
- logic_feasibility: LOCK.md, feasibility.py, aggregate.json, REPORT.md.
- logic_risk_engine: LOCK.md, REPORT.md, engine.py, benchmark.py, test_engine.py, aggregate.json, replay_check.json, SHORTLIST_LOCK.md, SHORTLIST_REPORT.md, shortlist_audit.py, shortlist_aggregate.json, shortlist_replay_check.json.
- sram_variance_diagnostics: LOCK.md, REPORT.md, variance_diagnostics.py, public_summary.json.
- sram_geometry_mechanism: LOCK.md, REPORT.md, sram_geometry_mechanism.py, public_summary.json, replay_check.json.
- sram_tsp_dose: LOCK.md, REPORT.md, tsp_dose.py, public_summary.json, replay_check.json.
- sram_effective_area: LOCK.md, REPORT.md, effective_area.py, public_summary.json.

No individual candidate coordinates, IDs, raw prediction arrays, fitted weights, or private file system links in these recommended source/aggregate files. Aggregate lists are limited to keys, fixed caps/seeds, statistics or area counts. Source contains declared experimental geometry shifts, deterministic seeds, thresholds and private local dependency filenames, not a list of candidate coordinates. Explicitly exclude private_pool.npz, private_shortlist.npz, private_delivery/, all ZIP, original datasets, candidate files, raw rows, logs, bytecode, and fitted weights. Neither the public aggregate nor public summary is a source of full local dependency artifacts.

## Regeneration prerequisites
Use the authorized local starterkit and existing model source/dependencies under practical/, delivery/, task1_vt_offset/, latent_kernel/. NumPy/SciPy/pandas/scikit-learn; locked seeds and BLAS settings. Do not publish generated private intermediate files.
1. Run logic_supported_pool/supported_pool.py --write from workspace root (its starterkit locator is relative to cwd); then logic_supported_search/search.py with the generated private_pool.npz path. It generates private_shortlist.npz and aggregate. The private pool byte hash and numeric-content hash are distinct; report them by their named semantics only.
2. logic_feasibility/feasibility.py evaluates its distinct fixed Sobol panel; requires the locked practical/conditional_logic.py SHA.
3. logic_risk_engine/benchmark.py requires old private locked points in rare/private_points.json; shortlist_audit.py requires full local completed supported-search aggregate and private shortlist. Keep both inputs private. Synthetic test_engine.py tests numerical logic, not circuit validity.
4. SRAM variance_diagnostics.py and sram_geometry_mechanism.py depend on the prior full local vt_offset_sram/kit_area_aggregate.json and r19_reported_aggregate.json with correct offsets, plus delivery/sram_locked_reconstruction.py. The geometry mechanism is run separately for kit_area and r19_reported. tsp_dose.py needs their full local mode aggregate outputs (not public_summary). effective_area.py uses the variance diagnostics helpers and original stencil. Full aggregates may be regenerated locally; pre-existing raw data/coordinate artifacts are not in the public repository.
5. Hardware timings descriptive only. Replay equalities exclude timing and do not establish hidden-task accuracy.

## Numerical and decision checks
- Logic shape pool: n/p geometry columns only; 9,600 unique seed pool, 9,452 nominal-legal, 8,689 both NN q90, selected 256 (192 within support-box-exit diagnostic ≤.35 and 64 additional (.35,.75]). Class B nested within A. The final audited full 8D NN q90 statement is 14/16 both polarities, distinct from guaranteed 7D input selection.
- Search: 243 grid-valid/monotone, 82 roots verified, 16 union shortlist (12 B nested within 16 A); 16/16 both models/both Q4096 seeds pass stressed (.001090908 probability at 3/1.35 nA), raw and hypothetical sensitivity criteria. Zero old combined class guard pass because speed guard fails. Best stress-stable worst-model proxy delay A7.460305/B7.575893 ps, not class speed-pass. Same-offset-model reference 7.9638608515 ps yields 6.3230%/4.8716% lower; strictly an internal proxy comparison, not actual score. Coarse target .0007 is tighter, not guard relaxation.
- Fixed-maximum work-function diagnostic: distinct 504 legal shapes, A/B coarse stress175/53; fine union18, nested B8, zero strict joint.
- Engine: old fixed panel max probability error 2.7756e-17, shortlist max 2.7106e-19, no guard flips. Observable timing depends on run; independent arithmetic replay exact.
- SRAM: all 480 nominal original cells meet nominal margins/current under both AVT conventions; strict joint six-sigma pass zero. Dominant threshold mismatch variance share RM mean per-cell69.60/61.87%, WM61.14/53.01%. These are squared finite-difference local variance attributions, not measured yield and not causal variance-deletion experiments. 
- Tsp−1.0 nm: 72 legal pairs, all nominal-read/margin improvements; balanced gain ≥3mV and RM6/read nondegradation 50/72 and 52/72, zero strict paired/absolute strict passes. No area/width change. Effective-area shifts +1/.5 and +2/+1nm: 54/24 legal, every pair ≥3mV balance, means +9.211/+18.586mV kit and +8.877/+17.870mV R19; strict0/0, nominal read-current degradation tradeoff, one raw point FD pass in stronger R19 shift. Raw point proxy is not an official median or p99.
- Strict SRAM screening uses original internal RM6/WM6 ≥8mV, nominal Iread ≥31uA, cell area reduction ≥2.5%; geometry/Tsp paired balanced gain and RM6/read nondegradation are separate relative guards; effective-area paired check uses balanced gain and nominal-read nondegradation. Raw FD point proxy is RM6/WM6≥0, nominal Iread≥30uA. The fixed first-order FD variance does not identify true population margins, and nominal current is not hidden MC median.
