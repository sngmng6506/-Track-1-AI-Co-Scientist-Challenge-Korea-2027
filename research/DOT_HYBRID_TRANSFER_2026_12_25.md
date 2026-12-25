# Transfer audit of the fixed latent-kernel hybrid (2026-12-25)

The B_RBF latent correction is an exploratory alternative, not a selected model. It failed prior strict nominal decision guards. Here we evaluate it with the pre-existing architecture, same training complements and fixed engineering scenarios. No new optimizer, candidates, official scorer, hidden labels, or MC. R11/R19 and the frozen B option are retained.

## 1. Fixed nominal query replay

Original six + Vth four views; all prior B grid/continuous/top5 metrics replay to 1e-10 and B_RBF metric/compatibility fingerprints exact. The union of actual and predicted log leakage breakpoints gives 3,468 intervals. Grid 90 caps, 73 true nonempty. Both models have exact optima 73/73 at k=1/3/5; charges 73/218/359. Unsafe queries B 0/4/5 vs hybrid 0/1/3. Predicted eligibility top5 recall 97.7619→99.2698% (equal-cell), attainable upper-decile recall 99.0476→99.2698%, wrong slots 5/359→3/359. Observed eligibility (oracle diagnostic) recall 99→99.7778%. This is confirmation of slightly safer shortlists, not a new optimizer.

| Continuum metric | B k1 | B_RBF k1 | B k3 | B_RBF k3 |
|---|---:|---:|---:|---:|
| Exact optimum mass (%) | 82.55383 | 82.79389 | 83.22454 | 83.29296 |
| Upper-decile hit mass (%) | 82.80566 | 83.01334 | 83.44333 | 83.48416 |
| Missed feasible mass (%) | .645362 | .474846 | .00768531 | .00402146 |
| Conditional regret (%) | .01114765 | .00939492 | .01101328 | .00938577 |
| Expected query charges | .83498088 | .83502206 | 2.465895 | 2.466077 |
| Expected infeasible charges | .006434 | .004770 | .0142085 | .0103397 |

k5 gives same observed optimal outcome as k3 both; charges 4.058850 vs 4.059309. An incremental improvement under almost identical costs, not budget savings. Vth four at k≥3 hybrid zero miss vs B .0016609%, Vth predicted top5 all targets recovered and zero unsafe. But p-joint new missed mass, n-lowVth/p-lowVth k1 missed increase, n-highVth/p-highVth regret and optimum degrade and n-lowW k≥3 unsafe increases. Prior strict guard not cleared. The cost is retrospective row-cap memberships, not actual TCAD. No independent inference from reused views.

## 2. Task3 held local distributions: no material transfer

Eight identical held group folds ×20 groups ×40 paired observations, no new MC. B prior pooled/per-polarity SD/AVT fingerprints exactly equal. Pooled SD MARE9.293860→9.285974% (relative decrease .08485%), RMSE3.049800→3.044917mV (.1601% decrease); n MARE slightly worsens9.451722→9.459109%, p9.135998→9.112839%. Vtsat pinball .002821015→.002821261V (+.00871%), logIon .003524831→.003524727 decade (-.00294%); paired conditional group-bootstrap delta intervals include zero. 90% marginal Vtsat coverage89.96875→89.953125%, logIon89.875→89.796875%; rectangle86.15625→86.109375% (expected~86.27%), ellipse89.734375% unchanged. All 15 noninferiority/calibration/RMSE criteria pass, but three preregistered ≥5% improvements fail (both pooled pinball and pooled SD MARE). Nominal accuracy gains do not materially transfer to supplied local variation labels; Ioff and circuit-tail observations not provided. Do not promote Task3.

## 3. Engineering implementation and memory

Full support residual kernel preserves the prior recipe. Query count N=1,200 per polarity; at conditional q1024 ×24 geometries, dense double-precision cross kernel alone requires ~225MiB and q4096 ~900MiB; in-place 2,048-row tiling bounds the cross-kernel workspace to 18.75MiB, without discarding any support or changing the bandwidth. Tiling reduces allocation, not arithmetic. Existing polynomial and curve arrays require separate allocations. Further time and model transfer checks below.

The full fitted hybrid adapter independently reproduces the original held-fit implementation when trained/predicted on the same 2,400 nominal TRAIN rows: max relative CP discrepancy 2.65e-16, log curves1.78e-15 decades, positive curves3.38e-15 relative. All other CP including derived totals bitwise equal B. Reverse row order equality, single rows, 2×1025 broadcasting, strict endpoint checks and additive threshold shift ordering all pass. Exact kernel tiling vs monolithic correction bitwise exact at 2051 rows, fit 3.68s in this run; process RSS~205MiB includes independent refits. Resubstitution errors are not held-generalization evidence.

An independent benchmark temporarily uses the existing fast intrinsic inverse, then restores the original nested solver. On all 2,400 nominal TRAIN rows, three alternating repeats: median wall .28177→.06339s (4.45×), inverse .24106→.02124s (11.35×). Identical preinverse CP/log targets; max Vt discrepancy1.2304e-9V, independent kit log closure1.3342e-8 decades; 58-curve discrepancies at most logId7.236e-8 decades, IdVd1.553e-7 relative, Cgg6.751e-9 relative. On existing 24 geometry stencils at input Vth=.375 with q256 and q1024, total time 1.3597→.2889s (4.71×) and 5.2522→1.3455s (3.90×). Same nodes; risk difference≤6.377e-9/1.798e-9 and zero observed threshold-status changes. All risks far from internal limit (closest gap~.219), thus no near-boundary guarantee. Inverse-only acceleration is a useful numerical option but does not make the hybrid a better design model or confirm production risk.

## 4. Task2 fixed iso-leakage

Unchanged seven official knob steps, separate reference leakage for each arm, original bracket/grid and bisection checks. Hybrid 7/7 numerical pass; observed 101-point monotone grid, max self-leak residual1.55e-11%, Brent vs 30-bisection delay difference1.95e-7pp. Nominal range gate **HOLD 6/7**: Tsh root overshoots upper nominal bound by 103.706 µV vs B56.881µV. Clamping to limit would raise leak above its reference .332284% vs .183028% for B; not allowed. Hybrid vs B mean absolute iso-delay contrast .00222866pp, max .00520446pp, ranks/signs 7/7; raw (unscored) n-Ioff direction Tsp changes sign for tiny response. Numerical continuity, no practical improvement.

## 5. Task4 fixed six previously speed-bound geometries

Same six private frozen base points/Vth without any reoptimization, exact conditional solver, two independent node resolutions (q1024/q4096), same shapes and common nodes. Recovered B historical numbers, independently implemented hybrid and production adapter match exactly (zero max differences for all six delays and both raw/stressed risk resolutions). Other six CP equal; no invalid at these nodes. Stressed q4096 relative risk decrease in five of six only ~0.40–1.48%; sixth increases ~0.32%. B and hybrid **0/6** pass existing .10909% internal target; raw3nA/1% both-resolution pass stays 1/6. Support 6/6 unchanged; marginal delay passes decrease 6/6→5/6 (one class-B delay6.850682ps >6.85ps). No new candidate selection or restoration to rescue a failed point. Approximate exact numerical wall B13.6s vs hybrid14.6s after fits for both caps.

The five already fixed local proposals (four single knob and one combined) were independently reconstructed by the prior exact B recipe, requiring old speed/raw/stressed q1024 fingerprints at rtol1e-10/atol1e-12, then replayed **without adjusting their existing Vth**. Hybrid q1024 only: 5/5 lower delay proxy (~.009–.012ps, .13–.19%) and lower raw/stressed risk, all B and hybrid 5/5 raw3nA/1% and speed/support pass estimates, 0/5 strict stressed pass. Minimum stressed hybrid .720389% is ~6.60× internal target. No new hybrid q4096, no new design or MC. The small changes do not move the acceptance frontier.

## 6. Task5 fixed SRAM width stencil

Same reconstructed 480 geometries and 24,000 deterministic local FD scenarios per arm, two previous variation coefficient conventions. B reproduces prior per-area outputs, both hybrid arms 0 invalid. Best WM6 for 2.5/3.5/5% nominal area reduction (mV) kit-area B −13.77483/−24.01988/−41.86312; hybrid −13.75601/−24.01989/−41.89388. R19-reported AVT B +5.30414/−4.42887/−21.37042; hybrid +5.33367/−4.42294/−21.39391. No strong gate pass 0/480 either arm, no new MC. Average WM6 change −.05788/−.06091mV and mean absolute difference .16454/.18058mV. The tiny maximum improvement under alternate coefficient does not establish overall benefit; preserve STOP.

## Decision and next evidence

The new model is an engineering-valid, numerically efficient exploratory alternative for nominal curves; it slightly improves held nominal shortlist quality. It does not show material additional improvement for Vth distribution, Task2, Task4, or Task5. Do not tune until the four failed cells disappear or lower any guard to force a result. Distinct next evidence must come from independent R11 parity/actual candidate archives or legitimately acquired target observations. No new MC, official submission, or candidate adoption was performed.
