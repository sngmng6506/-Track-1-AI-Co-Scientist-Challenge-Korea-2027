# Task3 — finite label reliability and target-input support

**No predictive model trained or compared in this diagnostic.** The 160 supplied training groups of 40 Vtsat observations are split by fixed sample IDs into 20+20 (contiguous), then examined under 256 prespecified RNG balanced partitions (seed271266; separate random permutations for each group). These are resplits of the same original observations, not repeated independent simulations. All previous odd/even bidirectional SD-disagreement means reproduce exactly at 1e−12 tolerance (n=19.7413%, p=20.8964%). That previous finding and prior Gaussian calculation are not claimed as new.

## Observed reliability of SD rankings

All SDs use ddof=1. Symmetric disagreement means equal-group average of (.5|SD_A / SD_B−1| + .5|SD_B / SD_A−1|). Pair agreement compares the sign of the difference between two groups separately across halves, excluding ties (none). Top and bottom quintile overlap is the fraction of A's extreme-quintile groups also in B's matching extreme quintile. Pooling n and p is a descriptive secondary check, since scores are per group.

| Scope | Fixed contiguous SD disagreement | Fixed Spearman | Fixed pair agreement | 256 random partitions mean SD disagreement | random mean Spearman | random mean pair agreement | random mean top/bottom overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| n (80 groups) |17.66%|.263|58.99%|19.10%|.154|55.36%|26.37% / 29.10%|
| p (80 groups) |20.60%|.111|53.45%|20.23%|.153|55.10%|28.91% / 18.58%|
| pooled (160) |19.13%|.199|56.62%|19.67%|.164|55.54%|31.04% / 24.02%|

Pooled random-partition 5th–95th ranges (conditional on this observed data, **not population confidence intervals**): disagreement 17.95–21.71%, Spearman .071–.244, pair agreement 52.28–58.29%, top overlap 21.88–40.63%. The average signed log(SD_A/SD_B) on contiguous split is −.024, falling within the resplit 5th–95th range [−.031,+.030], without establishing sample order independence.

For descriptive pair bins with the *full-40 sample* SD relative gap <10%, 10–20%, ≥20% (4,633; 3,467; 4,620 pooled pairs), random-partition mean rank-direction agreement is 23.29%, 57.19%, 86.64%. These bins are conditioned on a statistic using **both** halves: when the fused sample gap is small, opposite half orders can be favored by conditioning itself. These fractions cannot be generalized to independent samples or converted to certificates for new rank predictions. They reveal how unstable empirical fine rankings are on this specific finite panel.

Prior iid-Gaussian calculation for 40 observations gives population-denominator SD relative absolute error ~9.03%, sample-denominator known-population-SD comparison ~9.35%, and a 95%-central sampled SD/population SD interval [.779,1.221]. This is only an idealized finite-label resolution benchmark, not the distribution of the supplied labels, not an impossibility lower bound for model prediction and **not** an official score ceiling. The empirical random half-versus-half disagreement is close to prior ideal independent-20 normal illustrative 19.07% but modestly greater. Full-40 vs half-20 dependent disagreement averages 10.10%: comparing a full sample to its subset looks easier precisely because of shared observations. Prior held physical models had ~9.3% MARE vs the finite forty-sample training labels; no superiority or population error inferred from that proximity.

## Official MC target inputs only — no target labels

The fixed eight-dimensional input transform is the same log-geometry (raw logN/Vth0) standardized nearest-neighbor protocol used for nominal SRAM screening. Each reference set is standardized separately; divide closest target-to-reference distance by its own in-reference LOO 90th percentile. These cutoffs are descriptive support diagnostics, not confidence distributions. The nominal full device-training references contain only input geometry rows for this calculation.

| Polarity | Within MC train80 NN q90 / target20 | Within nominal train1200 NN q90 / target20 | Target inside all MC train marginal ranges | Mean analytic local nominal-box escape, MC train → target | Median target/train effective area ratio |
|---|---:|---:|---:|---:|---:|
| n |15/20|18/20|18/20|28.93% → 38.61%|1.006|
| p |19/20|19/20|17/20|30.72% → 29.53%|.989|

All target inputs obey nominal box and process constraints and are within full nominal-training marginal ranges. No exact geometry matches against either reference. The MC training reference is sparse, and the n targets have greater modeled local Gaussian geometric box-exit probability on average; no such increase for p. These probabilities are exact analytical products across the four varying geometry coordinates under the prescribed one-transistor independent Gaussian law, not an observed safety/yield or prediction-error rate. Median effective-area ratios are near one; area is not itself the full variance response. Per-axis MC-train marginal misses n: 2 Lg; p: 1 each Tis/ksp/W (overlap possible). The agreement of most target inputs with nominal data does not make their unknown group variance known. It motivates reporting model performance by input support where observations exist, not adapting on target labels.

## Scoring and practical decision

The official described zero point is at a 30% SD error; for scale only, use the illustrative linear mapping (100 max(0,1−MARE/.30), not asserted to be the hidden scorer, aggregation, or sample-size rule). Random pooled half-as-prediction vs opposite half averages 34.59% in one direction, 34.30% in the reverse; full-vs-half dependent comparison maps to 66.32%. These are **not** contest estimates. If 40 candidates are equally weighted and score is in the linear positive region, an extra 10 percentage points relative error on one design adds .25 pp MARE and reduces this mapped score .833 pp. Report held errors on the fixed sample labels, paired diagnostics and meaningful uncertainty, not small overfit improvements or a universal performance ceiling.

**Decision:** The provided observations are sufficient to validate approximate Task3 SD prediction against noisy finite group labels, but provide weak fine rank resolution and incomplete MC geometry-neighborhood coverage. Strong claims that a 0.1–0.5 percentage-point held MARE change is a true population/score improvement or transferred risk reduction are not supported by this diagnostic. A future independent larger reference-MC panel or official verification would resolve the practical uncertainty; no new model variant, tuning or candidate changes here.

Reproduce reliability.py with the authorized kit and previous decision_followup/task3_sd_resolution_aggregate.json. No labels/IDs/geometry arrays or individual predictions in aggregate.json.
