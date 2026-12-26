# SRAM feasibility-first trust-region Pareto search (frozen-model diagnostic)

**Decision: HOLD_DEVELOPMENT_STOP; no held bank, no selected-design adoption.**

## Why this distinct experiment

The broader 64+64 search had no exact known-feasible H5h warm-start rows in its common 16, and its fresh full-fidelity re-evaluation of the frozen 112-design union found no preferred joint raw pass. This experiment tests a small input trust region centred on already frozen, supported H5h reserve designs, under full 2000-draw discovery evaluation rather than a cheap pilot. It does not change the predictor or strict criteria, and does not prove physical feasibility. The old H5h reserve portfolio covered all four archived preferred tapes, but only 2/5 candidates passed all eight preferred mode/tape combinations. No previously archived outcome was used as an objective in this new search.

The prospective LOCK.md fixed the warm-start exact five + shared three perturbed-input proposals, two fresh common tapes, both preferred AVT modes, legal/contact/support filters, budget, selection rule, and promotion gate. Adaptation uses constraint-first Pareto ranks, crowding, tournament selection and local perturbation; no additional predictive training data, no result-dependent threshold change, no broader search.

## Matched discovery results

Both arms 32 accepted inputs, 128 charged helper calls; shared initial eight reused once. All 56 distinct inputs and 224 helper calls completed, 448,000 modeled draw memberships (2000 per call), 0 invalid calls. Each candidate evaluated in the same two fresh tape banks under both preferred AVT modes. The exact per-seed tape digests matched across rows/modes and were disjoint from recorded earlier banks. Cache receipts preserved per call; no repeated model calls, 32.09 s run time (no runtime superiority claim). Both arms share exactly eight rows, not independent.

| Metric (development only) | Common 8 | Warm Sobol, 32 | Local adaptive Pareto, 32 |
|---|---:|---:|---:|
| joint raw feasible across all four summaries | 6 | 14 | 27 |
| raw-feasible nondominated points | 6 | 11 | 25 |
| best fixed-feasible area saving (%) | 1.776895 | 1.776895 | 1.819396 |
| normalized zero-anchored feasible HV | .819752 | .932702 | .924047 |
| preferred strict+2.5%-area count | 0 | 0 | 0 |

Adaptive search found +13 feasible points / +14 nondominated points and used fewer proposed inputs (43 total, including shared three accepted; baseline 106 total), but did not improve hypervolume. Counts are conditioned on the exact same two new model tapes. The previous broad search on different inputs/seeds is contextual evidence, not a matched control for warming. All five exact old anchors were raw feasible across these four discovery summaries; **not** a physical or universal guarantee.

Selection was actually run on each arm with previously locked fixed-five rule, then identities frozen. All three chosen portfolios (including exact anchors) have 5/5 fixed joint-raw feasible candidates and 2/2 tape coverage here. Their best fixed-feasible area savings are 1.750000% (anchors), 1.776895% (Sobol), and 1.819396% (adaptive). Gain is only +0.042501 percentage points versus matched Sobol, +0.069396 versus anchors, below locked +0.25pp. At comparable area floor 1.776895%, maximum minimum RM6/WM6 slack is .518323mV Sobol but .187860mV adaptive; old anchors have *no* eligible comparable row (null). Therefore the locked +2mV slack alternative cannot pass. Coverage and area nonregression pass, but neither material improvement gate passes.

The old guard is unchanged: at discovery no row meets even preferred-mode strict+minimum-area condition. Full naive-area and all-mode strict qualification is not evaluated here (old_guard_count null); discovery all_mode_* summary fields correspond only to the two evaluated preferred modes. Do not infer actual strict pass, score, or model-independent yield. Held bank was not executed and no final candidate changed. No more width/geometry retuning justified by this result alone.

## Reproducibility and interruption details

Initial input-only setup assertion detected that historical widths are stored as a five-transistor-role array. Fixed array extraction [2,1,0] to match exactly original H5h helper's PU,PD,PG argument order before any objective output/call; initial setup failure logged. LOCK unchanged. Successful audit.py uses original checkpoint, verifies H5h bound policy/area and uses atomic private receipt per call with source/lock/archive binding. Prior input bytes unchanged. Safe public summary and source expose no candidate geometries/tape identifiers/private row metrics; do not publish PRIVATE_* or logs with raw artifacts. Independent replay audit may verify the candidate sequence and all summary arithmetic from private receipts without more model calls.
