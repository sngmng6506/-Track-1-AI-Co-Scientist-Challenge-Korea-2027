# A fixed-budget conditional p99 decision contract
The organizer's empirical p99 rule and a prospective population-model confidence
test are not the same. With 2,000 iid draws for each of five *fresh*, fixed, legal,
canonical-distinct designs, strict leakage exceedance counts K (# >3 nA) can be
used to label model-conditional feasibility. All calls must be included in the
lifetime ledger; the same draw produces leakage and delay, not two banks.

The existing public observed-safety verifier handles leakage-only. At individual
alpha .01, K≤9 gives a Bonferroni five-design leakage-only family; per-design
acceptance probability for true model exceedance p=.003,.005,.008,.01 is
.916386,.457616,.042702,.004837. This is not a rule for the contest scoring, QMC
or previously selected candidates.

The extension here fixes one joint 95%-or-higher family including both leakage
directions and delay p99 intervals for all five. Use K≤8 for certified model-
feasible, K≥34 for model-infeasible, otherwise HOLD. The generalized 0.99
quantile of delay lies between sorted observed ranks 1967 and 1992, inclusive,
under the fixed iid model assumptions, with the finite binomial tails computed
in `joint_plan()`. The summed upper error across five is .0456722.
A winner must be model-feasible and its upper delay bound strictly below the
lower delay bound of EVERY other candidate not certified infeasible, including
HOLD rivals. Selecting best among certified-feasible candidates alone is weaker.
Cross-design dependence is allowed by the union bound; iid within each design,
valid complete samples, fixed selection and true lifetime accounting are needed.
No physical guarantee, no actual score interpolation, no use on a historical
over-budget or unknown-budget design, no actual evaluation in this utility.

Run invented-data tests: `python -B -m unittest -v test_finite_budget_p99_decision`.
Flags attest assumptions, not verify them. The code consumes cached summaries
with exact named ranks and counts, not raw samples. Do not export actual summaries.
