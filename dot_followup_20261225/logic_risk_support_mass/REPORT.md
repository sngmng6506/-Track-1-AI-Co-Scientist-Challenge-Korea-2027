# Task4 — conditional leakage-risk mass by geometry support, exact fixed portfolios

**Key decision: merely improving extrapolation or replacing exterior predictions cannot resolve the existing speed-first stressed-risk failures, even if exterior risk is hypothetically zero and modeled interior remains unchanged.** The conservative risk-first portfolio trades lower risk for delay, and its stress margin is still vulnerable to modest conditional model error. Do not change any prior guard or promote either portfolio.

We reconstruct exactly the five archived speed-first proposals (four fixed one-knob and one exact previous combined-recipe replay); verify their historical fixed-point fingerprints. The 16 risk-first points are copied from the existing frozen private shortlist. No new design, optimization, or random tape. Reuse full-training OffsetCircuitModel and two previously used q4096 scrambles (271208,271220), existing 13-node delay, the raw 3nA cap/1% target, internal stress 3/1.35 nA cap/.1090908% target, and earlier hypothetical 2.645nA sensitivity cap/1% target. Existing exact legacy conditional solver is unchanged except that its final return exposes per-node conditional probability instead of mean. No p-threshold samples, device simulator or hidden scorer are added. Old common-seed and new both-seed metric fingerprints match at 1e−10 relative / 1e−12 absolute tolerance.

## Geometry support versus decision trade-off

| Fixed family | Nominal both-polarity 8D NN q90 | Analytic any geometry-box exit mean | Delay proxy mean / best ps | Both seed raw-pass | Both seed stress-pass | Both seed strict support/speed/stress |
|---|---:|---:|---:|---:|---:|---:|
| old speed-first (5) |4/5|41.299%|6.741 / 6.593|5/5|0/5|0/5|
| new risk-first (16) |14/16|33.197%|7.799 / 7.460|16/16|16/16|0/16|

These are different, unpaired fixed families, not a causal geometry change comparison or actual timing. The new modeled delay is on average 15.70% slower in this cross-family description; its best A delay 7.460 ps exceeds old cap 6.60, and best B delay 7.576 exceeds 6.85. Old five remain all speed/support admissible and raw-pass under both seeds, but only one passes the earlier 2.645nA sensitivity cap both seeds. New sixteen pass all stress, raw and sensitivity risk estimates both seeds, never the original speed guard. Shared geometry offsets mean one W offset affects both n and p width; Vt shifts are applied after nominal geometry and not treated as geometric box-axis exits. No perturbation is dropped, clipped, or resampled.

## Tail mass (unconditional probability contributions, %)

For each fixed candidate and quadrature node let q_j∈[0,1] be the original model-conditional leakage risk (p-threshold already integrated). With O_j=1 for out-of-box n or p geometry inputs, the existing mean Q=mean_j q_j is split exactly into Q_in=mean_j[q_j(1−O_j)] and Q_out=mean_j[q_j O_j]. Both retain the original N=4096 denominator; never condition away OOD mass. "Exterior share" is the mean of each cell's Q_out/Q, not the ratio of the displayed means. OOD here is only outside a nominal geometry bound, not empirical training manifold exclusion or measured physical out-of-spec.

| Fixed family & stress seed | Total risk | In-box contribution | Outside-box contribution | Exterior risk share (cell mean) | In-box-only exceeds stress target |
|---|---:|---:|---:|---:|---:|
| old 271208 |1.63390|1.36719|.26671|19.43%|5/5|
| old 271220 |1.66391|1.39709|.26682|18.77%|5/5|
| new 271208 |.06101|.04448|.01652|25.57%|0/16|
| new 271220 |.08004|.05304|.02700|31.48%|0/16|

Thus the old speed-first stressed violation is not mainly an exterior extrapolation contribution: even its interior contribution alone exceeds the target on every selected point and both tapes. Reducing the amount of exterior geometry or repairing an exterior predictor need not fix this. Changing actual design alters both mass components, so this is not an impossibility proof over the continuous design region.

At the raw cap, mean old risks .74856/.68231%, inside contributions .62745/.56308%; new totals .01826/.02470%, inside .01201/.01421%. Exterior relative share can *increase* as total risk falls; absolute exterior contribution nonetheless drops sharply. Across seed271208 nodes the mean dimension exits are old Lg25.55%, Tsh6.75%, Tis9.74%, W8.77%; new Lg21.68%, Tsh8.37%, Tis2.11%, W5.57% (overlaps, not additive). Certain dimensions become more interior, but this does not explain total risk or fully resolve support. Nominal both-polarity NN test is geometry-only and not a confidence interval.

## Conditional misspecification sensitivity

Even granting the favorable hypothetical that the modeled interior is exact, suppose the average conditional event probability on the exterior is underestimated by an additive e, with no change elsewhere. For points passing target t, their additional probability mass is e times modeled exterior fraction q. Their numerical headroom is e≤(t−Q)/q (units of probability; table in percentage points). The equations and reported ranges concern the same frozen samples, not probability validation over future process laws.

For risk-first sixteen at the stress guard, the minimum across-design exterior-error headroom is only .07813 pp at 271208 and **.02699 pp** at 271220 (means .16896/.09747 pp). At raw1% it is 1.4332/1.4230 pp minimum (means 3.5658/3.5286 pp). For old five at raw1% it is .33019/.41394 pp minimum (means .56998/.79237 pp). Arbitrary exterior error with interior exact gives conservative worst-case Q_in + q, and cannot certify any of these meaningful thresholds: q is itself tens of percent. This is an intentionally pessimistic sensitivity bound, **not** a suggestion that every exterior prediction is wrong. Even inside-box prediction error is unmeasured by this experiment, therefore neither the headroom nor the favorable-case model risk is an actual safety certificate.

## Decision and reproduction

The fixed old five already benefit from small local iso-speed cap/geometry changes, whose stress target failures remain; the new support-first 256-pool and high-work-function broad screen likewise showed no speed/stress joint pass. This additional risk-mass decomposition provides a novel *negative practical result*: repairing only exterior prediction misses is insufficient for the speed-first family even under the favorable unchanged-interior scenario. Risk-first offers conservative model estimates but is slower and remains dependent on actual model fidelity. No further support-only or surrogate optimizer is warranted by these findings. Preserve both portfolios privately and original strict guards. Independent actual device/circuit evaluations at fixed candidates, the authentic prior R11/R4 archive or real scorer-compatible evidence are the next meaningful gate.

Use support_mass.py and LOCK.md with the authorized kit and preceding frozen private points/artifacts (reconstruction takes the original archived recipe only). Aggregate output omits all individual coordinates, point IDs, per-node arrays, risk per individual point, and model weights.
