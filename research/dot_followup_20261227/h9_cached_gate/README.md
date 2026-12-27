# Cached-only tail diagnostic (generic)

This checker expects a **private, local, pre-existing** per-canonical-design JSON receipt. It does not access a simulator or produce new labels, and it does not supply any actual H9 receipt. The unit tests use only synthetic data.

```
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_h9_cached_audit
python h9_cached_audit.py local_private_receipt.json
```

## Minimal input contract

- One row per **canonical physical** design; duplicate exact IDs are rejected. Derive the ID using the established canonical design ledger (the checker cannot verify canonical equivalence or source manifests). Use a local opaque ID, not coordinates.
- `cohort` is `global` or `boundary`; `risk_band` is one of `1e-9` through `1e-2`, or `other`. Freeze both before direct outcomes. If cohorts overlap, deduplicate or analyze separately, do not claim unique count or simultaneous inference by concatenating. The script reports retained strata only, not an inclusion-weighted population estimate.
- `legal_geometry` is the supplied legal-design check, not independently reproduced. `moments` is a frozen candidate evaluation summary in mV and µA, with finite values and nonnegative standard deviations. The modeled pass is legal geometry and both margin mean−6SD ≥ 0 and median read current ≥ 30 µA. It is not guaranteed physical feasibility, real yield or official acceptance.
- `direct` contains the cached draws and counts of **strict negative** read margin (RM), write margin (WM), and their union. This per-draw reliability event does not include median read current and is not the official moment criterion.
- `importance` contains the cached draw count and raw importance **weight sum and squared sum** for all samples and for weights multiplied by each event indicator (RM, WM, either). The sum of squared contributions is not the square of the summed contributions. The checker also reconstructs the four disjoint bins (both, RM only, WM only, neither) to reject inconsistent weighted moments and impossible sample cardinalities. Numerical cancellations that leave an inconsistent moment pair fail closed; higher-precision cached sums may be required. Use raw likelihood ratios with independent target-valid proposal coverage and do not normalize by observed weight sum.
- `other_draws` should count *all other* charged helper evaluations (e.g., FD, pilot/optimization/proposal fitting, aborted/discarded work charged to this design, independent pass-tape evaluation and any alternatives), excluding draws already included as direct or IS. `prior_draws` is the full earlier charged count for the same canonical design across model or code variants, or `null` when uncertain. The receipt's ledger must be complete and non-overlapping before “reported within cap” is possible. The label is not an official adjudication.
- Explicit Boolean study flags in every receipt are **attestations**, not evidence created by this checker. Use `false` if not independently established. Set these to true only when the source/tape/proposal/ledger receipts establish the corresponding condition. In particular, an evaluation sample used to determine the pass/fail subset is not independent of direct failure counts from that very sample.

An illustrative **synthetic** receipt (do not interpret numbers as H9 data):

```json
{
  "flags": {
    "frozen_model_and_preselection": false,
    "frozen_strata_before_direct_outcomes": false,
    "pass_moments_independent_of_direct_counts": false,
    "independent_direct_bernoulli_trials": false,
    "proposal_frozen_before_is_draws": false,
    "proposal_support_and_likelihood_ratio_verified": false,
    "independent_is_draws": false,
    "complete_nonoverlapping_count_ledger": false
  },
  "rows": [
    {
      "design_id": "synthetic_local_test_only",
      "cohort": "boundary",
      "risk_band": "1e-5",
      "legal_geometry": true,
      "moments": {
        "rm_mean_mv": 6, "rm_sd_mv": 1,
        "wm_mean_mv": 6, "wm_sd_mv": 1,
        "read_median_ua": 30
      },
      "direct": {"n": 100, "rm": 1, "wm": 2, "union": 3},
      "importance": {
        "n": 10, "all_weights": {"sum": 10, "sum_sq": 10},
        "rm": {"sum": 1, "sum_sq": 1},
        "wm": {"sum": 2, "sum_sq": 2},
        "union": {"sum": 3, "sum_sq": 3}
      },
      "other_draws": 90, "prior_draws": null
    }
  ]
}
```

## Result interpretation

The aggregate output has all/modeled-pass/modeled-fail strata crossed with the retained cohort and frozen risk band. It contains no design IDs, coordinates, file paths, or model/tape hashes. But singleton/small strata and differencing overlapping all/pass/fail groups may expose individual summaries. Output is explicitly OWNER-PRIVATE and must not be publicly exported without separate authorization and an appropriate disclosure review.

Each mode reports pooled direct failures and draw-weighted IS expected counts. The two univariate Gaussian moment-based probabilities use the frozen moments; the union is bounded by their maximum and their sum (capped at 1), not by assuming margin independence. Comparing the union against the Gaussian upper bound is a conservative count ratio under those univariate Gaussian assumptions, not evidence of exact joint Gaussian behavior.

Conditional simultaneous Chernoff count intervals appear only with the required fixed-strata and direct-independent Bernoulli attestations. They concern the **sum of expected counts**, not each cell. Independent heterogeneous Bernoulli draws, **across every draw and every design in each pooled stratum**, are sufficient; identical per-draw risk is not necessary. Cross-group overlap does not defeat the Bonferroni correction. Shared tapes, outcome-dependent selection, or same-sample pass filtering can invalidate the conditional inference. Expected IS counts have uncertainty, even when inside a direct-count interval.

`ESS = S1²/S2` is a contribution concentration diagnostic, not a certificate. With an explicitly supported fixed proposal and independent draws, the empirical relative standard error of the raw estimator is `sqrt((n/ESS-1)/(n-1))` for `n>1`; all-zero contributions leave it undefined. A small empirical RSE does not rule out unsampled failure modes. A raw weighted estimate above one is flagged rather than clipped or normalized.

No per-design reliability certificate arises from zero direct failures, zero IS hits, aggregated calibration, or the reported official-like pass. Nothing here identifies the official hidden evaluator or real fabrication yield. If actual H9 per-cell cached receipts remain unavailable, the checker is only a reproducible contract and synthetic test, not new empirical evidence.

