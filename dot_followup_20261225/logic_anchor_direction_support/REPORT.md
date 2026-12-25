# H4a — observed-data feasibility of low-gate-drive recovery near risk-first anchors (STOP)

**No directly comparable local input directions are supported by the supplied TRAIN panel under the prelocked matching contract.** A further surrogate-driven drive-recovery claim would not establish measured directional evidence. This diagnostic reads geometry and IDs only, no Vtsat/current/capacitance outcomes, no predictive fit, new candidate or circuit run.

## Matching conditions

Reproduce all fourteen official Task2 all-legal polarity/knob counts and the two prior high-Vth0 Tsh counts exactly. A candidate endpoint pair under that contract changes a target knob by 0.5–1.5× its signed official step in magnitude, uses legal inputs, has each normalized non-target change ≤.15 and joint nuisance L2 ≤.25 and ≤target normalized displacement. Deterministic greedy matching by smallest nuisance displacement uses distinct endpoint rows within each option. Earlier studies require ≥10 pairs per polarity/knob; global finite secants remain confounded by the other inputs. The separate W+1 nm diagnostic is not an official Task2 step.

Local comparison additionally requires both rows be in the **same** risk-first frozen anchor's neighborhood: the existing per-polarity log-geometry eight-dimensional standardized nearest-neighbor q90 distance, using the correct Wn or Wp and exact chosen nominal Vth0, with each row within ±.025 V of the anchor Vth0. These neighborhoods are prespecified and don't select on current or other outcomes. A second fixed subset requires endpoint Vth0 difference ≤.005 V, since a small work-function difference may obscure leakage-recovery comparisons. Exact controlled pairs are separately counted on the whole legal input table by requiring all non-target variables identical, regardless of approximate local support.

## Results (disjoint pair counts, n/p)

| Knob | Prior global all-legal match | Both Vth0≥.45 V | Same risk-first anchor local | Local + ≤5 mV Vth0 difference |
|---|---:|---:|---:|---:|
| Lg +1 nm |16/15|2/2|0/0|0/0|
| Tsh +.5 nm |13/15|2/6|0/0|0/0|
| Tis +1 nm |10/13|2/2|0/0|0/0|
| Tsp +1 nm |12/14|0/2|0/0|0/0|
| ksp −1 |28/28|2/3|0/0|0/0|
| logN +.2 |7/11|1/4|0/0|0/0|
| W +2.5 nm |18/13|2/1|0/0|0/0|
| W +1 nm (additional nonofficial option) |0/1|0/0|0/0|0/0|

Only 19 distinct n training rows / 16 distinct p training rows belong to any of the 16 anchor neighborhoods. Median eligible training rows per anchor is only 1 for each polarity; maximum4/5 and minimum0/0. Every anchor-local comparison cell has **zero eligible pairs** even before greedy disjointness, not merely insufficient ≥10 disjoint pairs. Tightening threshold control does not change that. The global high-Vth restriction has fewer than ten pairs in every polarity/knob cell. No exactly controlled pair exists for these predeclared target-step windows in the legal TRAIN table.

Therefore the previous 13 qualified global Task2 cells and 206 observed finite-secants memberships do not supply local drive-recovery evidence for these risk-first designs at their chosen thresholds. This does not establish the absence of a useful effect, and q90 is a descriptive geometry proximity threshold, not a causal guarantee, independent sampling scheme or actual prediction-error bound. It establishes the missing controlled local comparisons under an unchanged contract.

## Practical measurement and decision

If independent authorized measurements or actual scorer-compatible evaluations become available, use several fixed legal risk-first anchors and a prespecified single-knob intervention at common nominal geometry. Hold all other design inputs constant; observe both n/p device curves at the original threshold and at independently measured same-leak restored common threshold when feasible. Measure Ioff directly (Vg=0, Vd=.65), low-gate drive component directly (Vg=.325, Vd=.65), and full-gate effective drive component at the actual half-drain bias (Vg=.65, Vd=.325). The last point was interpolated, not directly observed, in the earlier Task2 finite-secant proxy. Record corresponding Cgg/charge components, real FO3 delay and appropriately paired process-variation outcomes; changing current alone does not guarantee delay or p99 risk reduction. Keep common-Vth restoration and existing strict guards unchanged. Report failed pairs and matched support rather than screen by outcomes. This is a prospective validation recommendation, not a measurement or candidate selection.

**Disposition:** There is no new useful observed-data comparison to execute from the supplied panel for this local mechanism under the prelocked contract. Stop H4a claim/search based solely on these data and request independent evaluation access or the historical exact model/measurement archive instead. Maintain the previous frozen portfolios.

Files: direction_support.py, LOCK.md, INPUT_LOCK.sha256, aggregate.json (aggregate only, no IDs, candidate rows or per-anchor record).
