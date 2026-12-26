# Exact nonlinear component-moment screen — HOLD

## Scope and mathematical basis
For the supplied independent-transistor perturbation law, vm is a function of PD2/PU2 perturbations and vw of PG/PU perturbations. Thus WM=vm−vw has population mean E(vm)−E(vw) and population variance Var(vm)+Var(vw). This is conditional on the fixed learned device model, not a statement about actual fabricated SRAM dependence. With n iid draws, denote unbiased sample variances S² and sample covariance C. Then S²_WM=S²_vm+S²_vw−2C. Independence implies E(C | all vm)=E(C | all vw)=0, so C is uncorrelated with both component sample variances and each sample mean. Var(C)=Var(vm)Var(vw)/(n−1). Consequently the unbiased covariance-free variance estimator has variance smaller by 4 Var(vm)Var(vw)/(n−1), exactly. The corresponding ddof=0 estimates have the same finite-sample downward variance bias factor (n−1)/n and likewise a variance reduction. This does not ensure a smaller absolute error for the nonlinear square-root six-SD metric, nor one-sided conservatism. In particular, the sign of the omitted sample covariance is not constrained.

Fixed five earlier FD-passing cells and four previous 2,000-draw full geometry-residual tapes replayed without changes. Twenty supplied-helper calls reused the exact previous 40,000 memberships; full metrics, validity and support counts match the existing records exactly; per-draw WM component identity max discrepancy 0 V. No novel model or stochastic tape. All 80 prefixes use the exact supplied nonlinear output. Each estimate is compared to its disjoint held remainder of the same existing tape (primary standard metric); not population truth. Prefixes overlap across n and common random tapes are paired across cells.

## Frozen gate
| Prefix n | Standard held MAE (mV) | Independent-moment held MAE (mV) | Relative reduction | Change in p90 absolute error (mV) |
|---:|---:|---:|---:|---:|
| 64 | 19.1511 | 12.8841 | 32.72% | −6.6959 |
| 128 | 8.3311 | 4.5452 | 45.44% | −3.5950 |
| 256 | 4.2140 | 2.0775 | 50.70% | −1.1800 |
| 512 | 5.7856 | 5.7270 | 1.01% | +0.7630 |
| All | 9.3704 | 6.3085 | 32.68% | −15.4119 |

Both MAE and per-prefix p90 requirements met. However empirical screen decisions relative to the old full helper sample are worse on false passes: standard→independent ddof=0 strict 12→16; raw 18→20; WM-only and joint counts coincide. Raw false fails fall 10→6; strict false fails both zero. Independent ddof=1 sensitivity yields strict 11 and raw 19 false passes, still not uniformly improved relative to old standard ddof=0. These are sample classification discrepancies, not physical safety errors. Pooled prefix vm/vw covariance was −18.745 mV² (n=64 mean −50.694 mV²). Removing negative empirical covariance tends to decrease SD and hence increase estimated WM6; a more precise variance estimator is not a conservative certificate.

**Prelocked gate FAIL** due to increased empirical false-pass counts. Do not adopt the new screen, rerun broader candidate search, change thresholds, or reinterpret a favorable prefix as a separately passed gate. The mathematically sound independent-product estimator and descriptive magnitude improvement are worth preserving, but the intended one-sided decision benefit is unsupported. Source, LOCK.md, input fingerprints and aggregate result are retained; no coordinates or raw arrays in the report.
