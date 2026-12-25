# R24 — gradient-consistent optimization isolation (2026-12-25)
## Fixed study and result
R23 identified specific installed sklearn1.8.0 mean-loss/sum-output data gradient discrepancy via synthetic finite differences. R24 fixes intended objective independently (no sklearn patch), retains same split/IDs/R8 carrier/features/target transforms, and compares 3 residual MLP heads under the corrected objective with original R23 scores. Only the 12 predetermined 25%-budget blocks; all 4 workers COMPLETE. Remote plan commit 0baa1fe35e3524940af6ffb1d25b44fe392f3ec0 before real fits. No hidden data, MC, candidates. A: convergence plus ≥5% corrected agg7 held score gain each cell, 32 CP/Ioff guards. B: unchanged R23 representation 10% gain gate vs corrected full11 and old three simple controls, physical validity. **A FAIL; B FAIL.** Numerical convergence improved, actual held improvement negligible. R23 negative preserved.

## Numerical check
Fixed mean MSE + L2 in standardized output coordinates, tanh hidden with linear output, exact analytic gradient data term divided by Np, L2 alpha/N. No regularizing bias. Match sklearn Glorot initialization and seed per shape. Six synthetic finite difference tests 1/7/11 outputs alpha0/1 relative max1.45244e−9, independent actual module 12 cases including real widths rel max1.03415e−9, analytic max abs2.78e−17, all six initialization shapes exact. Three synthetic alpha1 optimizers converge. Correcting declared mean loss changes effective regularization relative to old inconsistent data-gradient direction; this measures correct objective/solver combination, not pure bug causal impact. Source and scope `round24_shared/SOURCE_NOTE.md` and independent audit. Do not claim all versions affected, maintainer confirmation, universal benefit, or novelty of standard calculus.

## Actual matched development comparison
12/12 anchor output scores+CP exact max_abs 0 and flags exact. All 36 corrected fits finite/nonincreasing loss; final/initial .5567–.5998. 31/36 status0 optimizer success, 5 maxiter500 status1, no ABNORMAL; before 36/36 abnormal. Full11 controls 24/24 status0, agg7 7/12; status0 often relative loss convergence with jac>1e−6, not stationarity or proof of global optimum. Independent audit 36,774 held row reconstructions (18,387 corrected + same reused 18,387 controls), max composite score discrepancy1.277e−14, raw Cgg percentage3.302e−13, CP5.685e−14; exact IDs/frozen hashes. 
| Primary cell | old agg7 | corrected agg7 | relative gain (%) |
|---|---:|---:|---:|
| R7 n |1.740798|1.740405|.02255|
| R7 p |1.013530|1.013072|.04513|
| lower n |.08309126|.08308487|.00769|
| lower p |.115293|.114757|.4652|
A convergence subcriterion passes, all four >=5% score gates fail and 32/32 respective CP/Ioff guards pass. B 0/20 score gain gates pass, 64/64 guards pass, 36 physical invalid model/design/seed rows persist (18 corrected +18 old controls, n<1 in R7n low subsets). RBF7 remains strongest in all 4 cells. Original R23 claim not rescued. No promotion.

## Stronger empirical bottleneck: sparse cubic physical anchor
Independent read-only R23 anchor audit: mean joint error low-budget vs full 1.73982±.42211 vs .017825 n (97.6×), 1.013325±.105879 vs .022857 p (44.3×); lower n .083209 vs .008761 (9.50×), lower p .114895 vs .008555 (13.43×). R7 150/155 centered train rows vs164 cubic columns; ranks149/154, nullities15/10, effective df ~146/150 at alpha.1, train median leverage ~.98. Held joint median regularized leverage ~550/514 vs full~3.08/2.61. Lower edge ~27 vs full~.83. Six invalid anchor design-seed occurrences n=.959–.9997, leverage1389–2475; three within carrier minmax. This is compelling evidence of sparse-geometry extrapolation difficulty; not proof high leverage caused a particular error or a universal mechanism. See `round24_shared/ANCHOR_DIAGNOSIS.md` and tables.

## Decision
A mathematically correct solver is good engineering, but held error gains far below fixed criterion. Original physical+residual option unchanged. R25 user-directed domain/data-first discovery will test which physical carrier assumptions systematically miss released observed compact labels, not another architecture/solver tweak. Prior work for physical scaling remains relevant; only stable data-supported mechanisms advance. Local outputs `round24_shared/`, `round24_*` workers, `round24_audit/`. Public aggregate only.
