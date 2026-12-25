# H4b — fixed Tsh−0.5 nm input-support feasibility, independent of circuit outcome

Only the original 16 frozen risk-first shapes are used. A single shared Tsh−.5 nm nominal change is applied, with all other geometry, n and p widths and original Vth0 unchanged. No model fit/eval, current, delay, leakage restoration, new MC, or candidate selection. Four nominal endpoints violate the Tsh lower design boundary, so **12/16 are legal**; all 16 still satisfy the process contact rule. No clipping or substitution.

## Matched nominal input support

| Descriptor | Original full16 | Original matched12 | Tsh−.5 legal12 |
|---|---:|---:|---:|
| Both-polarity 7D NN q90 excluding Vth0 |16|12|11|
| Both-polarity 8D NN q90 at unchanged Vth0 |14|10|6|
| Analytic geometry-box exit mean |33.197%|30.074%|38.276%|
| Class A analytic box support (≤.75) |16|12|11|
| Class B analytic box support (≤.35) |12|10|6|

The original support fingerprints 16/16 7D and 14/16 8D reproduce exactly; the modified legal matched subset loses one 7D pass, five original 8D passes (one countervailing recovery, net four lost), one A and four B passes. Geometry-box exit increases by 8.203 percentage points on average (matched min −17.373, max +29.452 pp). The model-independent analytic box-exit probability follows the prescribed joint shared global Gaussian geometry offsets; it is neither actual defect probability nor input-label error. Both-polarity input distances use exact role widths, separate log-geometry standardized TRAIN references, LOO nearest-distance q90. The 7D and 8D cutoffs are distinct empirical diagnostics, not formal confidence sets.

## Common Vth0 support availability is not leakage restoration

At fixed modified shape, an 8D standardized training neighbor with squared difference d_other² over all seven non-Vth coordinates lies within its polarity q90-ball for the nominal Vth coordinate v whenever

(d_other² + ((v−v_training)/std_Vth)²) ≤ q90².

For d_other≤q90, this defines an interval centered on the training sample's Vth0 with half-width std_Vth*sqrt(q90²−d_other²). Union intervals over training neighbors separately for n and p and intersect their unions with the legal [.25,.50] Vth0 range. This is the exact analytic input-only support set for some common Vth0, without choosing one. The procedure cross-checks that membership at original Vth0 equals direct 8D NN support.

All 12 legal modified shapes have a nonempty both-polarity intersection for *some* common Vth0; mean total supported interval length is 204.65 mV (original matched 218.32 mV, out of 250 mV legal nominal range). 12 have some supported value below their original Vth0, but only 7 have a supported value above original (original matched 12 below / 10 above). Six are unsupported at original Vth0 yet have some supported value elsewhere; jointly requiring the prior 7D support leaves 11/12. Neither interval existence nor length indicates that a value meeting the required tail-risk constraint and delay guard exists. Actual model-based retuning is separate, and real circuit observations are missing. No interval location, individual shape, or chosen Vth value is retained.

## Decision

Tsh reduction by this single fixed amount frequently worsens support despite retaining some potential common-Vth input neighborhoods. The independent H4a audit showed zero eligible observed local directional pairs on these anchors. A model-only drive or leakage change from a legal Tsh shift is not a measured paired response or physical risk verification. Keep all old guards; do not clip the four illegal endpoints, claim general robust support, or choose a retuning target from this input-only diagnostic.

Reproduce tsh_support.py with the supplied authorized TRAIN inputs, earlier frozen private shortlist and hash-locked artifacts. Aggregate report contains no design IDs, coordinates, weights or per-point intervals.
