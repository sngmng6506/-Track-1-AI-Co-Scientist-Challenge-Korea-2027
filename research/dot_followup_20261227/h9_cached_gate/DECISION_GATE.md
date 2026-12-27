# Cached-only decision gate for H9 follow-up

This protocol uses existing owner-authorized cached results only. It neither runs additional circuit evaluations nor supplies H9's unavailable receipts. It is a practical follow-up to the [public count audit](../h9_public_count_audit/REPORT.md).

## Gate 1: Is the apparent tail discrepancy relevant to feasible designs?

Freeze the definition of the modeled official pass, retained cohort, risk band, and margin window before inspecting independent direct failure counts. Separate rows passing both RM6/WM6 and median read-current requirements from failing rows; keep legal geometry separate. Report both the pooled direct count and actual denominator, raw IS expected count and failure-contribution ESS, and Gaussian marginal expectation (union only bounded absent a dependence model). Do not convert pooled calibration into a per-cell certificate. Include preselection, omitted cells, proposal fitting and draw/tape provenance. The checker is a descriptive validation tool; its conditional intervals require independent direct draws within and across designs and independently fixed pass strata. It cannot establish these attestations or lifetime canonical design identity.

## Gate 2: Does using tail information improve a decision?

Freeze candidate set and comparator policies before reading held cached tapes: (a) official-like best-of-five score using the existing model-based moment constraints and (b) a risk-aware policy, retaining mandatory official constraints. Compare within matched margin, area and risk-distance strata, with same area/objective and independently cached common evaluation tapes. Report feasible best-of-five objective, any-feasible fraction, joint failures, and risk as separate outcomes; do not treat the internal tail threshold as an official scoring rule. Same-tape fits and replays are not independent confirmation. Require a previously fixed material improvement and no worsening of comparator feasibility; if no independent held cache exists or effect is immaterial, HOLD. No new candidate adoption, real yield, official score or global optimum claim.

## Optional estimator, if raw cached draws with densities are available

For fixed independent direct draws from density f and importance draws from q, with proposal q frozen independently, set a=n_direct/(n_direct+n_IS). Reweight their recorded failure indicators by f/(a f+(1-a)q) and average over the deterministic mixture. This reuses existing evaluations and bounds the weight by 1/a, but it requires the actual sampled variation vectors, evaluable densities and support/independence evidence. The present checker consumes summarized ordinary IS receipts, not this optional estimator. See [Owen and Zhou, Safe and Effective Importance Sampling (2000)](https://artowen.su.domains/reports/seis.pdf) and [Wang et al., DAC 2009](https://users.ece.cmu.edu/~xinli/papers/2009_DAC_sram.pdf). As [Doorn et al., ESSCIRC 2008](https://pure.tue.nl/ws/files/3029899/638673.pdf) discusses, extreme Gaussian extrapolation assumptions and importance sampling already have SRAM reliability literature; our potential contribution is benchmark-specific constraint-boundary quantification and decision improvement, not a new generic IS theorem.

A 0-failure independent direct sample of 1,600 gives a one-sided 95% binomial upper bound of about 0.187%, far larger than a 1e-5 event probability. Thus an apparent rare rate cannot itself certify a candidate. No amount of re-analysis changes the number of observed outcomes.

## Current outcome

Generic checker (Python standard library) and 14 synthetic unit tests, independently reviewed and replayed. No H9 per-cell cache was available, no new simulation or actual score comparison, no private outputs published. Preserve all historical reports and cumulative-budget caveats. Owner-private derived outputs must not be publicly transferred by default, including singleton or differenced aggregates.
