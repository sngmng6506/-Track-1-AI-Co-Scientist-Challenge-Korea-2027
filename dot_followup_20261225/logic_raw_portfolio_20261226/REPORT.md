# Fixed support-pool official-raw percentile portfolio — modest modeled diversification, unchanged HOLD

A bounded test of the user's 2.3/2.4 nA nominal p99 targets and best-of-five official raw objective, not the prior strict stressed-risk search. Reused exact prior input-only 256 shapes, unchanged old priority reference candidate as one member, loaded both saved nominal carriers without fitting. Only fixed shared Vth0 roots allowed; no new base geometries, no retuning after screening, no actual scorer or physical reference outputs. All thresholds and the pre-output budget are in LOCK.md. The old strict stress target P(L>3/1.35 nA)<=.001090908 and original support/speed remain separate. Cache vs original conditional solver on fixed old lead both carriers max absolute difference 8.67e-19. All shape decisions frozen before fresh tape evaluation.

| Fixed pilot (q1024, tail .008) | Grid valid & monotone | Root verified | B-supported roots | Smallest offset delay proxy |
|---|---:|---:|---:|---:|
| 2.3 nA | 243/256 | 142 | 108 | 6.7163 ps |
| 2.4 nA | 243/256 | 145 | 111 | 6.6808 ps |

All 287 bracketed roots passed fixed verification. 26 limited candidates screened using both carriers and two independent development q4096 tapes, all qualified. Four predeclared distinct alternative slots filled plus the identical old lead, frozen at 243.2s. Five distinct shapes, range-normalized pairwise distance min/median .5955/.9572. Total execution 270.1s once (hardware/load specific, not a formal comparative speedup). The logical budget covers all grid/root calls; invalid batch isolation can repeat at most a bounded chunk once. No broader search. Original strict risk-first objective was more restrictive; current exercise compares raw modeled percentiles only.

## Independent model-tape holdout

Fresh two q4096 scrambles and four nonlinear helper tapes, two unchanged loaded carriers. 40 calls × 2,000 modeled candidate draws =80,000 memberships and 8 corresponding reference calls =16,000. All 48 finite, paired tape checks pass, no clipping. Four tapes are independent *model* tapes, same exogenous offsets across cells/carriers/reference; not independent physical observations.

- All 5/5 pass assigned target of 2.3/2.4 using conditional integration on both carriers/two fresh scrambles. All 5/5 raw QMC P(L>3nA)<=.01; max over all members/models/tapes .4683%. Strict old conditional stress+speed+support 0/5 (new 0/4).
- All 5/5 raw empirical p99<=3 nA across all eight model-tape combinations. But assigned target 2.3/2.4 empirical p99 held all eight combinations for only original lead (1/5, new 0/4). Both-model counts passing 2.3 and 2.4 are 1,5,5,5 on the four fresh tapes; every alternative misses on first common tape. QMC target is not a sample-quantile guarantee.
- Fresh old speed proxy pass 3/5, no strict old combination; new empirical stressed-count and class-specific speed across all four tapes 0/4. Full-eight-coordinate nominal training NN support both polarities 3/5 (3/4 new, old lead outside). Support not prediction/safety.
- Raw empirical leakage p99 overall range 1.769–2.596 nA; timing p99 range 6.448–7.856 ps. Model-conditional, not the official hidden scorer.

## Best-of-five under hypothetical uniform multiplier

For the *same* sample tape, a valid rowwise upper bound L_actual,i <= m L_model,i implies empirical linear quantile <= m model quantile (order-statistic monotonicity + positive homogeneity). Mere observed/reference ratios or average model error do not prove this assumption. For a percentage defined relative to model, 1.13/1.08 means allowable modeled p99 2.6549/2.7778 nA; relative-to-actual underestimate uses reciprocal (1/(1-.13),1/(1-.08)) and allowable p99 2.61/2.76. The 2.3/2.4 targets represent hypothetical multiplier headroom 1.30435/1.25, not calibrated uncertainty. Old 1.35 stress at probability .001090908 is stricter.

| Uniform hypothetical multiplier | Same fixed member raw-valid all tapes/carriers (of 5) | Portfolio joint raw-valid tapes (of 4) |
|---|---:|---:|
| 1.00 / 1.08 / 1.13 | 5 | 4 |
| 1.20 | 3 | 4 |
| 1.25 / 3÷2.3 | 1 | 4 |

These scenario multipliers yielded the same best-of-fixed-five speed diagnostics. Min delay among valid fixed members evaluated within each tape, never per-draw adaptive design selection or favorable model chosen. Both-carrier jointly valid, worst-carrier best relative gain vs same paired model reference by tape 16.736%,17.680%,16.652%,16.361%. Worst paired improvement of portfolio 16.3612% versus unchanged old lead alone 16.1877%, **+0.1735 percentage points**. Portfolio faster 6/8 individual model-tapes, mean paired gain +0.3520pp, maximum +1.1273pp; no additional coverage because the original lead alone is raw-valid on every tape. One new fixed member has worst paired gain 16.3612%, but no new member fulfills assigned conservative p99 cap across all new tapes. These are small modeled gains and no independent actual scorer evidence, not a claim of points or acceptance.

**Decision HOLD**. A useful practical result survives: input-supported diversified shapes can be competitive under official-style modeled raw 3 nA criterion and 8/13% hypothetical scaling, and have modest speed upside within the fixed portfolio. No new strict pass; no actual reliability, robust safety or official submission. Stop repeating same proxy search absent new opportunity; preserve frozen alternative privately and original priority benchmark/guards.

## Reproduction and independent arithmetic audit
Use only authorized local kit, already saved checkpoints and existing private input pool/lead. Source run.py requires private files and refuses to overwrite frozen portfolio. Public release may contain LOCK.md, run.py, aggregate/screen/pilot/qmc aggregate, REPORT.md, audit_replay.py/audit_aggregate.json only (no private NPZ/MC metrics or data-linked digest). Independently recomputed all six prespecified multiplier scenarios and per-tape sample counts via explicit loops, all validity/tape memberships 48/48, joint per-tape gains and individual model-tape wins match prior numerical tolerance. Additionally show the alternate denominator 8/13% transforms in audit aggregate as descriptive arithmetic on the same sample results, no extra model call. No public push by this worker.
