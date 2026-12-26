# Final Task5 fixed mixed-portfolio safety margin review — model-only HOLD

**Verdict:** retain the exact fixed 5-slot mixed option as the strongest score-facing *modeled* portfolio, not an independently proved safe or submitted design. The 2% row is close to write/read-margin boundary on several existing tapes; 1.25% low-area fallback is essential. No new model/calls or membership changes occurred.

## Method and check
Read-only frozen records: 48 fresh (two primary AVT modes ×4 paired 2,000-draw tapes ×6 exact union rows) and 84 archived (three AVT modes ×4 tapes ×7 union rows); verify 40 owner-only mixed receipt metrics exactly, same tape identities, original source bindings, 0-loss summaries identical to previous frozen results. Mixed five actual rows/4 geometry groups vs reserve five/five. Subtract simultaneous hypothetical read and write margin losses of 0,1,2,4,6mV from both RM6/WM6 and median read-current losses of 0,1,2µA from every recorded row, requiring **both primary AVT modes** to satisfy raw RM6/WM6≥0 and median current≥30µA. This is a deterministic sensitivity test on observed modeled summaries; not confidence interval, distributional guarantee, hardware or actual score. The archive and fresh banks are reported separately, no post-output selection. 15 combinations per policy per bank.

## Best-of-five conditional feasible area

Current losses 0–2µA did not affect any result. Tables therefore apply to **all three tested read-current losses**. All intact portfolios retain at least one feasible raw candidate on all 4/4 tapes at every tested combination, in both banks.

| Simultaneous RM6/WM6 loss | Fresh reserve mean best | Fresh mixed mean best | Fresh mixed worst best | Archived reserve mean best | Archived mixed mean best | Archived mixed worst best |
|---:|---:|---:|---:|---:|---:|---:|
| 0mV | 1.750% | 2.000% | 2.000% | 1.625% | 1.750% | 1.500% |
| 1mV | 1.6875% | 1.8750% | 1.500% | 1.5625% | 1.6250% | 1.500% |
| 2mV | 1.6875% | 1.8750% | 1.500% | 1.5000% | 1.5625% | 1.250% |
| 4mV | 1.6250% | 1.7500% | 1.500% | 1.3750% | 1.4375% | 1.250% |
| 6mV | 1.5625% | 1.6875% | 1.250% | 1.3125% | 1.3125% | 1.250% |

Fresh +6mV/+2µA mixed best per tape [1.25,2,1.5,2]%, reserve [1.25,1.75,1.5,1.75]%. Archived +6mV/+2µA both [1.25,1.5,1.25,1.25]%. Mixed never loses paired best area to reserve in these fixed 15-grid comparisons, but higher-area advantage vanishes for historical 6mV stress.

## Joint-min slack and leave-one-geometry-out
Slack is min of RM6/WM6 across both primary modes (mV) and separately min median Iread−30 (µA); no mixing their units. Worst over modes×4 tapes grouped by area level:

| Mixed area | Fresh worst joint margin (mV) | Archived worst joint margin (mV) |
|---:|---:|---:|
| 1.25% | +8.828 | +7.006 |
| 1.50% (two slots: range of per-slot worst) | +1.210 to +4.057 | −1.707 to +1.836 |
| 1.75% | +0.392 | −1.396 |
| 2.00% | +0.763 | −0.954 |

Minimum mixed read slack across every row and tape is +9.267µA fresh, +9.226µA archived; tested ≤2µA losses are far smaller. Current feasibility is not limiting on these records. Nominal mixed fresh 2% row raw-all8 pass does **not** mean a 2% design with a >1mV safety margin. The 1.25% fallback explains intact high-stress coverage.

Remove every row of one exact seven-knob geometry group at a time (geometry-shared widths removed together), no replacement; report minimum any-feasible tape count and minimum mean best area across all possible single-group removals, with up to +2µA read loss. Read loss has no effect on these diagnostic outcomes either.

| Margin loss | Fresh reserve worst coverage | Fresh mixed worst coverage | Archived reserve worst coverage | Archived mixed worst coverage | Fresh mixed worst mean best |
|---:|---:|---:|---:|---:|---:|
| 0mV | 4/4 | 4/4 | 4/4 | 4/4 | 1.75% |
| 1mV | 4/4 | 4/4 | 4/4 | 4/4 | 1.6875% |
| 2mV | 4/4 | 4/4 | 3/4 | 3/4 | 1.6875% |
| 4mV | 4/4 | 4/4 | 1/4 | 1/4 | 1.6250% |
| 6mV | 3/4 | 3/4 | 1/4 | 1/4 | 1.25% |

At +6mV worst single-group removal leaves a zero-best-area tape in each fresh portfolio; historical +4mV leaves only one feasible tape. Dependence on low-area reserves is a real model-conditional limitation; do not assume 5 independent failsafe candidates.

## Old strict/naive separation
The unperturbed old stricter circuit [8mV,8mV,31µA] diagnostic and formal area≥2.5 plus all-three-mode guard remain distinct. Fresh two-mode joint strict circuit best mixed [1.25,2,1.25,1.5]%, but formal old strict full admission exactly zero due to every area below2.5. Archived naive-area mode raw zero for every tape/portfolio; no fresh naive evaluation. No proof of actual SRAM safety, score guarantee, candidate causality, final adoption or official submission. Stopped after fixed sensitivity grid; no new simulation or further tuning.
