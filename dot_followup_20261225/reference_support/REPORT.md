# Official reference input support — geometry-only check

**Scope:** 1,200 supplied nominal training design inputs per polarity, only the eight geometry columns. Assemble the official logic reference by replacing the official reference-device input Vth0 with the supplied reference-logic Vth0 and using the supplied widths. No response columns read, no fitted models, no real or surrogate circuit evaluation, no candidate changes. Prior six candidate shapes were reconstructed exactly from the previous private lock solely for aggregate proximity comparison; no coordinates or row-level inputs output.

## Nominal input support

- Zero exact matching training geometry in either polarity.
- Reference lies on the nominal ksp upper boundary, just beyond the empirical train maximum (gap as fraction of specified range: .02167% n / .117% p). Its nominal input Vth0 is near the upper empirical decile (empirical CDF 90.25% n,91.25% p). Other dimensions remain inside empirical min/max. This is an edge query, not a matched observed circuit.
- Nominal nearest neighbor distance (Euclidean normalized by official range) is .37051 n / .23262 p, so radius .25 contains 0/1 neighbors. In standardized log-geometry metric used by the models, nearest distance 1.24647/.77357 is below train leave-one-out q90 1.57301/1.59385, with 7/4 neighbors inside that radius. Metric thresholds are descriptive, not validated predictive-error bounds.

## Fixed geometry perturbation support

Use prior Q1024 seed 271207 and Q4096 seed 271208 (same first four shared Gaussian geometry shifts in the five-dimensional conditional risk stencil). Additive dVt is applied to the extracted compact threshold after the nominal model prediction, and is therefore not a shifted input Vth0 feature in this proximity audit. No clipping.

| Both-polarity metric | Q1024 | Q4096 |
|---|---:|---:|
| Either polarity outside nominal geometry specification box | 17/1024 (1.660%) | 69/4096 (1.685%) |
| Either polarity outside empirical min/max | 1024/1024 | 4096/4096 |
| Both within spec-normalized distance LOO q90 | 977/1024 (95.41%) | 3913/4096 (95.53%) |
| Both within standardized log-feature LOO q90 | 996/1024 (97.27%) | 3987/4096 (97.34%) |
| Both within standardized log-feature LOO q99 | 1022/1024 (99.80%) | 4090/4096 (99.85%) |

All empirical box exits occur because ksp is fixed at the reference extreme, while rare true spec exits are Lg/Tsh perturbations. Analytic independent-four-coordinate shared-offset spec-box exit = 1.66719%, consistent with QMC. Do not call the 100% empirical box exit a failure probability or interpret the 97% nearest-neighbor statistic as model coverage. The example illustrates why box-edge and nearest-neighbor support differ.

## Compare previous locked six

Analytic joint geometry box exit fractions of the earlier six candidates ranged 3.3002%–71.5654%, median 37.6604%, substantially above the 1.66719% reference. For Q4096 the earlier per-polarity standardized nearest-neighbor q90 fractions ranged 41.55%–94.87% n and 72.17%–96.53% p, versus reference 98.90% n and 98.29% p. Reference is comparatively mild variation support despite fixed ksp edge. Even agreement with its one official scoring Monte Carlo p99 anchor (3 nA, finite hidden sample, not population truth) cannot calibrate extrapolated candidate risk, demonstrate true independent FO3 accuracy, or certify electrical safety. No new simulator access or official score.

Source and lock checked; independent re-execution aggregate exact. Public summary omits normalized reference position coordinates; no candidate inputs, training rows, labels, weights, or raw draws in summary.
