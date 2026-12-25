# 2026-12-26 — boundary prediction, numerical risk and safety contract

**Decision:** retain existing R11/R19 and frozen B choices. Save B_RBF as an engineering-only alternative; no new finalist, score or validated physical safety claim. The empirical evidence improves nominal curves and the efficiency of development diagnostics, not the circuit acceptance frontier.

## New corner holdouts (not new data)
Frozen B and B_RBF, separate n/p Lg × Tis q30/q70 intersections, all four corners, held geometry groups excluded from each fit. 873 distinct held examples across eight views; 695 overlap earlier development-view union. Unchanged hyperparameters; no post-result tuning. Equal-view comparisons:
- I–V error .01875370 → .01130657 (39.71% lower); C–V .00036035 → .00024543 (31.89% lower); combined .01370364 → .00835582 (39.02% lower).
- p95 absolute log-Ioff error .01109013 → .00827579 (25.38% lower); p95 optimism 38.52% lower.
- All eight I–V, C–V and optimism summaries improved, 7/8 absolute leakage p95 improved, no physical curve violations. Other six CPs equal.
- Finite nine-cap safe optimum 95.8333→97.2222%, false/missed 0. Continuum safe optimum 96.1991→96.9449%, false mass .817862→.497251%, no missed feasible cases in either arm; conditional regret .0219787→.0152050%.
- Strict cell gates 85/88, **FAIL**: one p95 deterioration, two continuum false-mass increases (high-Lg/low-Tis n,p). Four pooled decision gates pass. Second-process aggregate byte replay exact. No independent new dataset.

## Fixed circuit diagnostics
All existing geometry and Vth values are frozen. No new simulator runs or optimization.
- Six bases: exact-vs-intrinsic independent replays match. Root 11.783→3.004 seconds, 3.92×; independent reviewer 12.284→3.020 seconds, 4.07×. Same 123,036 inverse memberships, actual kit nominal closure ≤1.295e−8 decades, max risk difference ≤1.143e−9, delay ≤3.260e−7 ps; all classifications identical. Raw pass 1/6, speed 5/6, internal stressed pass 0/6.
- Five old fixed proposals: Q4096 raw risk range .3390–.8848% (5/5 raw + speed/support); stressed .8198–1.8638% (0/5, minimum >7.5× internal target). B and previous hybrid fingerprints matched. Exact/fast results identical in all threshold classifications; maximum risk discrepancy 7.44e−10, speed discrepancy 2.44e−7 ps. Observed Q4096 speedup 2.63–3.13×. No simple promotion.
- Six bases, 8 new prelocked nested scrambled Sobol nets: raw max per-point range q1024 .26980 percentage points → q4096 .12884 pp; stressed .44600→.13851 pp. Every seed/resolution same raw/stressed classification as old exact result. Nearest q4096 raw distance to threshold .02796 pp. Maximum nested q1024 vs q4096 raw error .13271 pp; numerical integration sensitivity is much larger than inversion error. These are empirical model-conditional stability checks, not confidence intervals or true-safety estimates.

- Five fixed proposals, same eight nested scrambles: raw 40/40 pass at each resolution and stressed 0/40; no classification change vs legacy. Q4096 raw within-point seed range max .095141 pp; stressed max .138224 pp. Minimum raw headroom across both resolutions and seeds .093550 pp; maximum raw .906450%. Minimum stressed risk 5.93× internal target. No physical safety certificate.

## Task2 boundary precision (not a rounding artifact)
Frozen compact response and independent FO3 formula reproduce supplied calculator. At 48/64 instead of 24 current bisections, Tsh input work-function overrun above 0.50 V remains +56.88075 µV (B) and +103.70521 µV (B_RBF); endpoint leakage excess +.183026% and +.332284%. Nominal clipping changes root-relative delay by .02299/.04169 pp; the nominal gate still HOLD. Starterkit baseline uses a wider root bracket [.2,.7], but specified nominal domain .25–.50; output CSV contains delay, not work function. No justification to force endpoint, change official constraint or declare official admissibility. No exact matched reference/endpoint observations in train.

## Engineering delivery
Hybrid checkpoint has original B NPZ plus private kernel NPZ, both no pickle, provenance binding. On 2,400 train inputs and 600 input-only evaluation geometries, reload is bitwise identical to original adapter, all 58 curves physically consistent, no violation. Checkpoint-only 600×70 export byte-identical, ~0.49 seconds; private packaged source replay also verified. Raw data, weights, original candidate coordinates, generated CSV/NPZ remain private. No labels or official scores.

## Safety is the next practical gate
[Safety contract](../dot_followup_20261225/risk_resolution/SAFETY_CONTRACT.md): geometry feasibility is deterministic, model-conditional risk integration only checks computation, and genuine safety needs independent true-evaluator observations under the target noise law. For an illustrative 2,000 independent true simulations, ≤12 exceedances yields a one-sided 95% exact binomial certificate against p≥1%; for five predetermined designs and Bonferroni .01 per design, ≤9 exceedances. This is not an official evaluation rule and requires valid independent data and sufficient budget. Existing nominal observations do not establish rare circuit-tail discrepancy bounds. Prioritize recovery of exact R11/R19 model and existing independent candidate/MC evidence; if new true evaluations are available, freeze candidates, uncertainty budgets and validation before using them. Do not loosen safety targets or spin further on identical proxy sweeps.
