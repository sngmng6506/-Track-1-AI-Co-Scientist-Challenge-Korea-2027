# Task 5 — input-supported SRAM geometry replication

**Decision: retain the Lg/Tsh/Tsp mechanism as a design clue; HOLD candidate adoption.** A fresh deterministic pool reproduces balanced-model gains, but the strict joint screen is not robust across the four locked AVT conventions. This is a local finite-difference circuit surrogate, not true circuit Monte Carlo, physical yield or organizer-scored results.

## Input-only pool
Geometry-only authorized TRAIN files (1,200 each polarity) gave 2,400 distinct observed 7-tuples, 2,363 nominally legal, and 1,735 with both-polarity q90 nearest-neighbor support at each of three savings widths. Hash ordering plus farthest-distance greedy selection retained 64 geometries (no exact old Sobol geometry overlap), including observed input Vth0. Max selected normalized NN distance across three n widths and p width = 0.99744. Selection signature `c4b6273e76419a18f71e2c15964aa9c014adb8c42fb98c06b7b2cbf52ce74320`; only private pool file contains coordinates. The pool and lock were written before model outcomes. Uniform widths preserve exactly 2.5%, 3.5%, 5.0% area savings. At each endpoint legal process and geometry bounds were checked without clipping; endpoint support measured but not used for selection.

| Arm | legal/192 | retained both-polarity support |
|---|---:|---:|
| Original |192|192|
| +1 Lg, +0.5 Tsh, −0.75 Tsp nm |63|50|
| +2 Lg, +1 Tsh, −1 Tsp nm |27|17|

Same fixed OffsetCircuitModel, 50 local FD stencil evaluations per cell and AVT convention (common geometry derivative reused), 282 legal cells per convention; no model-domain failures. Only two already-frozen shifts evaluated. The strict gates remain RM6>=8 mV, WM6>=8 mV, nominal Iread>=31 µA. The required paired gain is min(RM6,WM6) up >=3 mV with no degradation in RM6 or Iread.

## Strict joint results

| AVT scenario | Original | +1 shift | +2 shift |
|---|---:|---:|---:|
| kit_area (total fit) |0/192|0/63|0/27|
| R19 reported |4/192|1/63|0/27|
| full geometry-residual |4/192|1/63|0/27|
| simultaneous marginal p95 adverse scenario |1/192|0/63|0/27|
| strict all four |0/192|0/63|0/27|

All strict point passes also meet retained NN support, but no all-four candidate is eligible. The R19/full combined1 point pass is on 2.5% area saving and also meets paired improvement. At adverse marginal upper coefficient (+1 arm), max WM6 among legal endpoints falls to 4.373 mV, below 8 mV. The +2 adverse max is −1.973 mV. An original uniform baseline does pass the hypothetical adverse scenario, but it fails kit_area and does not establish robustness; the pool is model-generated evidence only.

The full geometry-residual AVT is an in-sample fitted coefficient; the simultaneous upper scenario uses precomputed marginal nested bias-corrected p95 values and is **not a calibrated joint 95% CI**. Exact fitted values remain private and can be reproduced from authorized source data. The kit-area convention may double-count some geometry variation when combined with explicit geometry stochastic perturbations; nevertheless its conservative sensitivity screen is not removed. Actual organizer MC remains unknown.

## Paired mechanism replication

| Arm | matched | balanced ≥3 mV with RM6/current nonloss in ALL four | mean balanced gain kit/R19/full/upper (mV) | mean Iread gain (µA) |
|---|---:|---:|---:|---:|
| +1 |63|57|12.532 / 12.336 / 12.336 / 12.368|+1.223|
| +2 |27|24|22.927 / 22.474 / 22.474 / 22.566|+1.576|

All 63 and all 27 legal shifts gain ≥3 mV in balanced min under each convention, but the stricter RM6 and current paired nonloss criterion reduces to 57 and 24 (6 and 3 failures respectively). Retained both-polarity NN support subset meets the strict paired gain in 47/50 and 17/17 respectively. Full residual mean RM6/WM6 gain = +13.025/+11.534 mV (+1), +23.530/+20.786 mV (+2). Independent local geometry-only box-exit probability decreases on average by 3.179 and 7.230 percentage points; this is a support diagnostic, not safety. Thus model-only gain is reproducible across a distinct input-supported pool; legal-endpoint attrition and strict joint failure persist. The stronger shift is not justified as an adoption despite larger average gains, since 27/192 endpoints are legal and no transformed point has robust strict pass.

## Reproduction scope
`pool.py` reads only TRAIN geometry before writing `private_pool.npz` and `pool_aggregate.json`; `evaluate.py` checks exact regeneration and existing pool hash before loading labels for the frozen fit. `aggregate.json` is public aggregate-only; no IDs, coordinates, individual output records or model weights. The nearest-neighbor condition is a descriptive out-of-distribution screen, not predictive safety proof. Do not publish private coordinates or use these runs to claim real MC/official score. No candidate selection, adoption, submission or push performed by this slot.
