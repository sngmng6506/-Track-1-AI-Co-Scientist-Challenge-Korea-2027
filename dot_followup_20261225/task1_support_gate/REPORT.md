# Task1 input-support taper: no adoption (2026-12-26)
This fixed input-only q90/q99 support taper tests whether withholding the latent Gaussian residual far from training support improves robustness. It does **not** calibrate uncertainty or guarantee safety. All 18 views reuse development TRAIN data and overlap. No new labels, hidden/test data, MC, search, or model/candidate changes.

Same frozen B/B_RBF, exact archived five curve metric fingerprints (maximum absolute difference 0); 3,010 held memberships, zero invalid curves, monotonicity/cross-bias or same-current endpoint failures, all six other CP bitwise equal. Using only train-standardized log geometry, nearest-neighbor distances with self excluded, full residual within empirical q90, cosine taper to zero at q99. Memberships: 1,772 full, 869 partial, 369 zero.

| Equal-view metric, all18 | B | Full B_RBF | Support taper |
|---|---:|---:|---:|
| IV | .02182891 | .01499727 | .01702488 |
| CV | .00044044 | .00033536 | .00036657 |
| Composite | .01602073 | .01111606 | .01257181 |
| p95 abs log Ioff | .01643729 | .01253994 | .01434754 |
| p95 optimistic log Ioff | .00706972 | .00455694 | .00567070 |
| Strict checks versus B | — | 191/198 | 186/198 |
| Full cells passing | — | 11/18 | 10/18 |

The taper improves over B in equal-view summaries but **worsens every aggregate curve metric versus full correction**. Composite +13.10%, p95 absolute Ioff +14.41%, p95 optimism +24.44%. Old10 strict tests 106→103/110; corner8 85→83/88. No previous full-RBF failed cell is repaired; n_lowLg_highTis newly fails p95 Ioff, further p95 and false-miss/optimism issues inside existing failed cells. All four aggregate decision gates vs B pass (both RBF and taper), grid metrics unchanged from RBF. Continuum false-selection .00486014→.00494712, missed feasible .00001163→.00003074, regret .00012212→.00013288, safe optimal .890832→.889443. Strict gate fails. High nearest-neighbor distance alone does not establish that the residual is harmful; suppressing it discards useful corrections in these panels. No post-outcome retuning.

Reproduction: existing authorized starterkit, same prior sources; the script reads the full local aggregate of latent_kernel/latent_kernel.py and latent_kernel_two_axis/two_axis.py to verify exact comparators. Regenerate their aggregate JSONs locally first if only public summaries are present; neither supplied raw data nor model artifacts are part of the public result. Run python support_gate.py from any location with project paths intact. Public summary deliberately excludes full local diagnostic records (no model weights, raw coordinates, IDs, predictions).
