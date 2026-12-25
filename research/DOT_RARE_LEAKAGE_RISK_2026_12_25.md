# Task4 rare leakage risk — speed-first and numerical integration diagnostics (2026-12-25)
Continuation of [bounded leakage](DOT_BOUNDED_LEAKAGE_COORDINATE_2026_12_25.md). B smooth nominal device model retained, no new training, geometry expansion, MC, blind/official outcome, candidate promotion or R11 comparison. This round asks whether numerical integration or actual modeled tradeoff blocks the old fixed shapes.

## 1. Speed-first test, fixed 125 process-legal shapes
Prespecified 17 Vth0 values (.25–.50) delay monotonicity test, same old risk direction from 17-grid q256 B replay (empirical, not proof of continuous monotonicity). Support caps .75/.35, delays 6.60/6.85ps, high-power risk target .001090908 and stressed leak cap 3nA/1.35 unchanged. For each class, choose largest **observed** speed-feasible Vth0 by safe-side 16 bisections between last safe grid point and next one, reject local ordering violations. Both q256/q1024 at same speed bound; 4096 independent fixed seed271208 at lowest three fine-risk points per class if no joint pass, descriptive only. No model changes, guard relaxation or search expansion.

|Class|Support/speed eligible|Min q1024 risk | Ratio to internal risk target | 256/1024 joint pass | 4096 top3 pass |
|---|---:|---:|---:|---:|---:|
|A|117|1.053591%|9.65793|0|0/3|
|B|43|2.467519%|22.61894|0|0/3|

Same 125 legal shapes shared; class memberships overlap. 125/125 delay grid monotone, zero local ordering/final speed/support rejects, 17 A and 5 B upper endpoint. Fixed 4096 risk values at three lowest fine-risk points: A 1.177248%, 2.589934%, 3.047179%; B 2.402969%, 2.415687%, 2.520602%. All materially exceed the internal threshold. Original full exact run 58.72s, parent duplicate of speed/fine selector (skipped already-run 4096 solely to export local point identifiers for separate diagnostic) exactly reproduced min and counts. [Source](../dot_followup_20261225/practical/smooth_speed_first.py). This is stronger evidence the **tested tradeoff** is not simply integration resolution. Not a proof of continuous monotonicity, global infeasibility, actual yield or official Task4 failure: the strict stress/power guard and delay caps are internal, not the official 3nA/q99 criterion.

## 2. Accelerate same physical inversion without changing model
Continuous intrinsic current inverse, not bitwise-identical to finite kit ids iterations. For target I, u=-IRs,w=VDD-2IRs,q=I/K, admissible 0<q<4w, solve intrinsic overdrive with fixed tighter bracket and inverse softplus, check strict Vt0 interval and actual kit ids closure, no clipping. Same six B held views: 12.33–15.71× median inverse speedups (3 repeats), max Vt0 discrepancy 1.442e-9V, max actual log-Ioff closure 1.346e-8 decade, mean IV difference <=5.43e-9. This is a numerical acceleration, not novel physics.
Same locked first 24 legal shapes, Vth0=.375, old p-conditioned risk solver, q256/q1024 exact vs continuous:
| Nodes | Inverse rows | Whole risk acceleration (agent) | Max absolute risk difference |
|---:|---:|---:|---:|
|256|12,288|4.79×|6.91e-9|
|1024|49,152|6.36×|3.83e-9|
Parent rerun 5.66×/6.98×, identical max risk differences; all target values bitwise equal, closure guarded, 0 status changes. All risks far above internal threshold on this fixed slice; boundary-level numerical stability not proven. [Kernel](../dot_followup_20261225/practical/fast_intrinsic_inverse.py), [benchmark](../dot_followup_20261225/practical/conditional_kernel_benchmark.py). No replacement of frozen exact solver; later use needs spot reference checks.

## 3. Nested GH on n-workfunction, QMC on four shared geometry dimensions
Condition on geometry; independently integrate p shift by previous monotone threshold method, integrate n shift by fixed 16/32 Gaussian-Hermite nodes without recomputing CP for every n shift. Prelocked fallback points first two process-legal prior seed shapes at .45/.50, no selection by risk. Geometry QMC256/1024 independent seeds 271210/271211; 5D controls 256/1024 (same CP rows) and 8192/32768 (same n/p conditional evaluation rows as GH32).
- Max coarse/fine GH32 discrepancy .00184367 vs same-CP QMC .00767927 (76% reduction; fixed ≤50% baseline gate PASS).
- Max 16→32 order difference at fine geometry .000014088 < .0001090908, gate PASS.
- Equal-current-count high QMC discrepancy .00076441 (better than GH); fine GH vs high QMC difference max .00021391. GH fine 2,048 CP rows + 32,768 conditional evaluations/point vs high QMC 65,536 CP rows + 32,768 conditional evaluations, wall .31–.34s vs 5.69–5.76s (~17×); same-CP low-point QMC .225–.229s, *faster* than GH. Distinguish CP and integration costs.
- Four fine GH p=.024862631,.000288071,.187372707,.006879543; matched conditional-count QMC .025009480,.000350628,.187430097,.007093452; same thresholds classifications, none has near-target margin. All expensive controls completed in 33.91s.
[Source](../dot_followup_20261225/practical/gh_threshold_replay.py). Narrow deterministic reproducibility gate only; no candidate effect or confidence claim.

## 4. Defensive mixture importance RQMC at exact speed-bound diagnostic points
[Locked experiment](../dot_followup_20261225/rare/IMPORTANCE_LOCK.md) and [source](../dot_followup_20261225/rare/importance_compare.py). Six fixed lowest-fine-risk diagnostic points from speed-first, 3/class. Unmodified conditional p integrand and exact nested B inverse; 5 standardized Gaussian dims. q=.5 phi + .5 phi(shift), shift magnitude2.5 along deterministic local log-current gradient, equal quotas, full density ratio weight, not self-normalized. Four independent scrambles at each total 256 and 1024 nodes/arm/point, no new kit Monte Carlo or tuning. The 4096 earlier points not used to pick the tilt. Point identifiers and all geometry private.
|Metric|Plain|Mixture|
|---|---:|---:|
|mean absolute low-high replicate-mean gap|.001817308|.000140527|
|max absolute low-high gap|.002895925|.000297170|
|max high-budget replicate full range|.003073825|.002143650|
|sum timed integration seconds|8.211|8.334|

92.27% smaller average discrepancy and 30.26% smaller maximum high-budget range at comparable wall time; locked ≥30% mean reduction/no increased max range PASS. Not all individual ranges reduce. All 48 estimates per arm across points/budgets above target; mixture 1024 means in [0.011657,0.030503], fixed points still far beyond guard. Weights bounded by 2, diagnostic mean .9958–1.0077 (256), .9985–1.0019 (1024); raw weight ESS fraction .5888–.5943. No finite-sample confidence certificate: independent scrambles independent only across nets, not nodes; full range is not CI. No candidate change.

## Decision and practical contribution
Stop identical fixed-shape Task4 search. Numerical improvements make future comparisons faster and more stable but do not create acceptable fast/low-leak candidates. Positive research contribution is the measured practical workflow: bounded directly learned physical leakage coordinate, numerical acceleration and rare-risk variance reduction, and explicit diagnosis of risk-speed tradeoff rather than claiming all tasks improve. These established techniques are not novel by themselves: [Gilbert, Kuo & Sloan 2023](https://doi.org/10.1137/21M146658X), [Liu & Owen 2023](https://doi.org/10.1137/22M1479129), [Hesterberg 1995](https://doi.org/10.1080/00401706.1995.10484303), [Hagiwara et al. 2014](https://doi.org/10.1587/transele.E97.C.280). Task1 curve improvements measurable in supplied development data, Task3 noninferiority, no Task4/5 improvement demonstrated; original R11/R19 remains protected. Next useful gate is actual R11/candidate/MC archive matched comparison or genuinely different design mechanism with plausible material gain; do not remap official task score or keep spending on unchanged 125 shapes.

Independent read-only audit verified the exact full proposal weights, half quota and four scrambles, the locked six point provenance, discrepancy calculations and all risk outcomes. Timed loop comparison excludes one deterministic nominal-gradient overhead of 20 CP rows per point (120 total), versus 61,440 CP rows per arm; no adaptive fitting. All high-budget repeats exceed internal target by at least 9.379× (plain), 10.424× (mixture). The high-budget means disagree by at most .00051243 per point, not confidence bounds. This supports the fixed-point modeled tradeoff diagnosis independently of the 4096 reference.
