# Task5 constrained evolutionary Pareto vs Sobol — HOLD_CONFIRMATION_STOP

## Question and prospective comparison
User suggested more complex simultaneous objectives. This is genuinely new adaptive algorithm comparison, not another fixed width-dose sweep or nominal predictor fit. Frozen offset_RBF and prior AVT coefficients loaded, supplied nonlinear SRAM helper used as objective; no simulated TRAIN labels, no surrogate training, no physical/official scorer. Official modeled raw pass = both RM6,WM6 >=0 mV and median Iread>=30 µA, maximize area saving. Old strict [8,8,31] and area saving >=2.5%, all three modes retained as separate guard. All nominal designs passed exact geometry/width/process and input-only q90 role-support constraints. Geometry space prelocked ±12% legal range around five existing reserve anchors, widths and 0–5% saving jointly parameterized exactly by supplied area function.

Feasibility-first NSGA-II-style nondominated sorting, constraint violation for infeasible, Pareto rank and crowding for environmental selection and tournaments. 16 common accepted Sobol proposals; adaptive arm 3×16 new objective-feedback offspring, baseline 48 additional accepted Sobol, exactly64 accepted distinct designs per arm. 81 Sobol/70 adaptive input proposals (17/6 unsupported prefilter rejects), no nonlinear invalid. Prefilter budget cap8192 each. Two primary AVT models × one common fresh 256-draw tape for each candidate; objective vector maximizes (area%, worst-mode RM6, worst-mode WM6, worst-mode median read). Hypervolume is exact union of dominated four-dimensional boxes from zero reference (unit scales [5pp,20mV,20mV,10µA], subtract 30µA from read), raw feasible only. No new candidate choices from fresh confirmation. Source and LOCK hashed before outcomes.

## Pilot comparison (conditional on one 256-draw tape)
| Arm | Raw feasible 16/32/48/64 | Best feasible area saving @64 | Feasible HV @64 | Raw Pareto count |
|---|---:|---:|---:|---:|
| Sobol | 0/2/3/3 | 1.6006582% | .56320121 | 3 |
| Pareto evolution | 0/0/0/1 | 2.4540515% | .36615040 | 1 |

Adaptive best area +.853393pp exceeds prelocked +.5pp area gate, despite worse HV (~35% lower) and fewer feasible rows. Both old strict count0. Exactly five frozen rows per arm selected with same deterministic rule (best area, slack, objective diversity, then smallest violation; pilot raw-feasible 3 Sobol/1 adaptive). Private selection lock persisted before fresh evaluation. Shared common initial computed once, 128 charged helper calls/arm, 224 actual calls/57,344 draws, all valid, no budget extension.

## Fresh confirmation
10 unique chosen rows ×3 AVT modes ×4 fresh2,000-draw tapes, all120 calls valid =240,000 modeled memberships. Same four tapes for both arms and across modes, independent of pilot. No model change or data refit. Per prelocked preferred both-mode joint criteria:

| Fixed five-slot policy | Raw pass count each of four tapes | Any member pass tapes | Best-area worst | Strict all12 / old guard |
|---|---|---|---|---|
| Sobol | 0,0,0,0 | 0/4 | 0 | 0/0 |
| Pareto evolution | 0,0,0,0 | 0/4 | 0 | 0/0 |

No fixed row passes all eight preferred checks or all12 raw. All40 candidate×tape worst-two-mode WM6 fail; all40 worst-mode RM6/read pass. In full residual alone Sobol1/20 raw, adaptive0/20; in marginal p95 and naive kit-area both0/20. Confirmation FAIL, sole pilot-area advantage did not transfer. Total actual344 helper calls, 297,344 draws, elapsed ~37s for this run; no hardware/true speed guarantee.

## Post-lock fidelity diagnostic (no new helper calls)
Compare candidate-specific pilot worst-two-mode summary to each of four fresh worst-two-mode summaries. Aggregation over all five selected per arm:

| Arm | mean RM6 fresh−pilot mV | mean WM6 fresh−pilot mV | mean read fresh−pilot µA |
|---|---:|---:|---:|
| Sobol | −9.662 | −23.664 | +.201 |
| Pareto | −9.959 | −22.526 | +.218 |

All 20 candidate×tape margins decrease within each arm. Pool all four initially raw-feasible candidates (three Sobol/one adaptive; no private individual row):
pilot worst-two-mode mean RM6 47.901→38.298mV, WM6 6.689→−16.311mV, read 41.867→42.079µA (fresh mean over 16 memberships), 0/16 fresh preferred raw passes. Shift in sample count from256 to2000, tape and pilot-based selection are confounded, so no claim that a universal correction or a unique causal source was measured. Strong practical evidence this 256-draw screening contract was insufficient for the chosen policies, and objective complexity cannot rescue unreliable screening alone. The older 11 fixed-pool 256↔2000 full-residual selected rows and this 10-row bank could support a future separately locked cross-bank fidelity audit; both are selected rather than representative, and no correction/tuning is performed here.

**HOLD_CONFIRMATION_STOP.** No more evolution/dose search, posterior tuning, candidate export, guard changes or adoption. Both methods failed the prelock. The result is conditional to these data-supported neighborhoods, fixed search/budgets and supplied frozen model; does not establish global physical infeasibility, simulator error magnitude, true yield or official score. It suggests prioritizing screening fidelity and uncertainty-aware decision validation over adding optimizer complexity for its own sake.

Reproduce with authorized workspace, frozen prior private artifacts and kit: python audit.py in a clean copy of this experiment directory (refuses overwrite of private pilot), no network. python recount.py consumes persisted private pilot and holdout records without model evaluation; safe aggregate only. Keep PRIVATE_* arrays/rows, checkpoint/kit, binding digests and candidate predictions PRIVATE. Public-safe lock/code, public_summary.json, recount_safe.json, REPORT.md omit coordinates and per-candidate predictions. Independent static verification exactly reconstructed accepted latent sequences including ranking/RNG, proposal counters, per-role NN support (384 checks), legal geometry and area, all eight HV values, selected portfolios, all10 holdout bindings and 120 paired calls.
