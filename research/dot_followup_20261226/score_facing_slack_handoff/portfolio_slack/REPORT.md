# Fixed candidate portfolios: deterministic score-facing slack audit (26 Dec 2026)

This is a **retrospective, no-new-simulation sensitivity calculation** on the still-frozen H4j, H4k and H5h results. It neither selects/reorders candidates nor relaxes original adoption criteria. Distinct H4j and H4k tape banks were verified disjoint and are not combined or paired. Each bank already contains matched common modeled process tapes for both carriers, candidate rows and its own reference. H5h uses the exact original two fixed policies on shared tapes of three AVT modes with the same model, widths and checkpoints. No physical or hidden-scorer results, new MC calls, training or external evaluation.

## Task4: leakage multiplier versus retained paired delay gain

For candidate c and the same saved tape t, let L(c,t) be the **maximum** of the two carriers' empirical leakage p99 values in nA, and G(c,t) the **minimum** of the two carriers' reference-relative delay reductions in percent (each using its own same-tape reference). Under a purely hypothetical same-draw uniform leakage inflation m, raw model eligibility for that candidate/tape would require m L(c,t) ≤ 3. This presumes a pointwise bound that has **not** been measured; it is not a true error factor or actual reliability estimate.

The largest multiplicative scenario covered by some fixed-set member on each saved tape is min_t max_c 3/L(c,t); for one fixed member across all saved tapes instead take max_c min_t 3/L(c,t). For every m, modeled objective is min_t max_{c:m L(c,t)≤3} G(c,t), reported only when each tape has an eligible member. We never choose a different candidate for each model within one tape; raw eligibility is logical AND across both carriers. All target arms were frozen for their original challenge experiments; a five-target set is **only a retrospective policy arithmetic** here, not a prevalidated competition portfolio or fresh selection.

| Separate bank and existing set | Raw m=1 worst best paired delay reduction | F1=1.2204 worst | F2=1.249375 worst | Maximum uniform hypothetical multiplier covered on all four saved tapes |
|---|---:|---:|---:|---:|
| H4j priority anchor alone | 16.1674% | 16.1674% | 16.1674% | 1.331836 |
| H4j priority five existing targets | 18.2938% | 17.5772% | 16.8929% | 1.332790 |
| H4j supported conservative five existing targets | 14.3218% | 13.2773% | 13.2773% | 1.342613 |
| H4k separate prelocked geometry-diverse five | 16.3612% | 16.3612% | 16.3612% | 1.316657 |

All entries have an eligible member on each of their four model tapes at m=1/F1/F2. H4j's five priority arms individually cover all four tapes for 5/2/1 members under those respective factors. H4k covers 5/3/1 respectively; these are **different repeated model banks**, so individual gains and tolerance values are descriptive, not matched comparison evidence across H4j and H4k. At m=1.35 (the old stress amplitude **not** old stress probability), these high-score sets cover only 3/4. The old conservative anchor is the one high-headroom low-speed compromise (m ceiling 2.955216, worst gain 3.7459%). No actual guard pass or safety acceptance follows.

H4j fixed individual priority targets 2.05/2.2/2.3/2.4/2.55 have all-eight-membership inflation ceilings 1.332790, 1.241578, 1.187398, 1.137741, 1.070567 and worst paired gains 16.1604, 16.8551, 17.2902, 17.7052, 18.2938%. This makes the aggressive 2.55 arm's score/headroom tradeoff explicit: +2.1264pp against the original same-bank lead, but only about 7.06% uniform inflation allowance on these receipts. The support-class B 2.2 arm has ceiling 1.249842, only 0.000467 above the hypothetical F2, coherent with the earlier narrow leakage/speed margins. It is a support-diverse reserve lead, not calibrated safety. The old stress+speed+support guard remains unchanged and no new design passes.

Delay is also uncertain. If the true candidate/model delay multiplier divided by the true reference/model delay multiplier were at most 1/(1-Gmin/100), then the worst paired gain remains nonnegative on these observations (equality permits zero). For the priority old anchor this illustrative ratio is 1.192854; 2.55 arm 1.223897; conservative2.2 arm 1.147115. No such multiplier has been measured or bounded; the model leakage scenario does not itself justify leaving delay unchanged.

## Task5: margin/current summary error sensitivity and slack

Using original H5h's full-residual and marginal-p95 primary scenarios, on each same tape t and candidate c independently take the minimum across the two modes of each circuit summary (RM6, WM6 in mV, median Iread in µA), then define M(c,t) as min(RM6,WM6) and I(c,t) as the minimum median current. For hypothetical summary-error allowances dM≥0 mV (common downward shift in BOTH six-sigma margin summaries) and dI≥0 µA (downward shift in median current), the raw-like sensitivity condition is M(c,t)≥dM, I(c,t)≥30+dI. This is not a change to the MC variation law, nor a calibrated mean/SD/current error model or proof of six-sigma safety.

At fixed dI, the common margin-loss ceiling across all four existing tapes is

    min_t max_{c:I(c,t)≥30+dI} M(c,t)

(one fixed member version is max_c min_t with the current condition required on every tape). A negative value means the original model condition already fails to attain all-four coverage. The original max-area policy has ceiling **−0.954079 mV**; the reserve policy has ceiling **+7.005813 mV**, unchanged for dI=0,0.5,1,2µA, for both any-member and one-fixed-member coverage. This adds an interpretable robustness distinction beyond the raw 4/4 versus 2/4 paired count.

| Hypothetical common margin loss, median read loss | Max-area best area saving per tape (%) | Reserve best area saving per tape (%) | Any-feasible tapes (max / reserve) | Fixed members all4 (max / reserve) |
|---|---|---|---|---|
| 0mV, 0µA (original raw-like) | 0, 2, 2, 0 | 1.5, 1.75, 1.75, 1.5 | 2 / 4 | 0 / 2 |
| 1mV, 1µA | 0, 2, 0, 0 | 1.5, 1.75, 1.5, 1.5 | 1 / 4 | 0 / 2 |
| 2mV, 1µA | 0, 2, 0, 0 | 1.5, 1.75, 1.5, 1.25 | 1 / 4 | 0 / 1 |
| 4mV, 1µA | 0, 2, 0, 0 | 1.25, 1.75, 1.25, 1.25 | 1 / 4 | 0 / 1 |
| 8mV, 1µA | 0, 0, 0, 0 | 0, 1.5, 1.25, 0 | 0 / 2 | 0 / 0 |

Zero means no candidate passed on that tape, not a valid zero-area design. Both policies still have zero raw passes in the legacy naive-area AVT mode and zero original strict full-guard cells. A hypothetical 7mV allowance here is only deterministic slack over these exact saved summary values under preferred scenarios; neither its uncertainty nor its transfer to actual official evaluations is established.

## Disposition

Private candidate-format handoff is worthwhile for the locked alternatives, not because the actual hidden scores are identified but because it makes correctly frozen design claims replayable when an authorized evaluator becomes available. For Task4, the existing original lead, high-gain aggressive and support-diverse reserve represent **different** conditional tradeoffs. Task5 reserve policy is preferred on these paired finite-model tapes and maintains meaningful summary slack versus max-area, while both still fail the old full guard. This audit does not cure domain/model uncertainty; no new formal promotion, official submission, or additional geometry/target/width/seed sweep is justified without a genuinely new decision-relevant question or independent data.

## Replay verification

Run `python audit.py /path/to/track1_private` using authorized saved receipts. The source only reads existing records, checks matched cross-model/common-tape conditions and distinct banks, verifies H4j original per-arm leakage maxima/gain minima and raw8/8, H4k fixed member counts and prior worst portfolio gain, H5h 84 unique valid mode×tape×union-cell records and previous raw primary best-area/pass counts plus both zero all-mode/strict guards. It never emits private coordinates, candidate IDs, data-linked digest values or raw MC. `aggregate.json` contains the resulting aggregate arithmetic and scenario counts. All assertions passed; 0 additional model calls. No official intermediate point interpolation is assumed.
