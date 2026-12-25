# 2026-12-26 — work-function-anchored threshold residual: strongest nominal candidate

## Decision and mechanism
**Major practical nominal prediction progress, still an engineering-only candidate.** Design input Vth0 (work-function setting) and extracted compact Vt0 are different. Predict residual Δ=Vt0−Vth0 in linear volts; reconstruct Vt0=Vth0+Δ, retain the six independently predicted compact components from B. Fixed standardized polynomial ridge α=.1 and scalar Gaussian residual KRR λ=.001, median positive train pair distance. No clipping, test-label input or tuning. Descriptive full provided nominal data: geometry-adjusted linear slope of Vt0 versus Vth0 ≈.99886/1.00074 n/p; offset SD .02721/.02705 V vs recovered threshold SD .07863/.07753 V. Fixed unit anchor removes about 88% of centered threshold variance in this supplied synthetic population, not a universal law. Input Vth0 is documented design variable, not extracted truth. Independent geometry-only replay confirms zero held-label leakage.

## 1. Complete population fivefold
Fixed SHA partition 960 train/240 held per polarity/fold; every provided nominal 2,400 row appears exactly once held, no identical geometry overlap, no selection. Separate independently rerun results and unchanged shipped CompactNet architecture (2×64 tanh, max_iter2000, alpha1e-5, seed0). Zero baseline warnings. Observed label metrics:
| model | IdVg log MAE (decade) | IdVd MARE | Cgg MARE | p95 leakage log err | illustrative score |
|---|---:|---:|---:|---:|---:|
| shipped CompactNet | .04238325 | 5.01464% | 1.66707% | .24434019 | 63.5999 |
| frozen B | .00118404 | .129854% | .025613% | .00751879 | 99.0871 |
| B_RBF | .00073884 | .080758% | .018138% | .00498237 | 99.4241 |
| anisotropic latent RBF | .00046677 | .053783% | .012715% | .00311700 | 99.6228 |
| new Vt0 offset_RBF | .00017570 | .028757% | .007235% | .00092753 | 99.8215 |

Illustrative normalized clipped-linear metric uses supplied endpoints 0.1 decade/10%/10%; exact official scoring pipeline/hidden scores are unavailable. No model selection from these figures. New offset_RBF vs ordinary hybrid: I–V errors down 76.2%/64.4%, C–V down60.1%, p95 abs Ioff down81.4%, p95 optimism .00375209→.00071442. Both offset variants pass 80/80 vs B and B_RBF; anisotropic 80/80 too. All B-family/offset arms 0 false-safe and false-abstain at nominal individual 3/6nA cuts, shipped baseline 42/20 false-safe and 22/25 false-abstain. 909/1139 truly safe device labels; not circuit chance constraint. All physical curves valid. Independent re-fit baseline and OOF audit exact (rounding≤1.5e−14), offset OOF repeat byte-exact. Reused TRAIN population and historical model selection; not independent fresh data.

## 2. Stress comparisons — independent geometry-only replays
26 previously reused/specified held cell definitions, 4,930 held memberships; every outer fit uses train complement; only 8 GEO columns passed into all held inference. Prior metrics/gates exact, all four arms physically valid, unchanged other six CP. Offset_RBF vs isotropic:
| Panel | composite before→after | p95 Ioff before→after | strict passed |
|---|---|---|---:|
| old10 | .01332426→.00230865 (−82.7%) | .01595126→.00129737 (−91.9%) | 95/100 |
| Lg×Tis 8 | .00835582→.00281775 (−66.3%) | .00827579→.00143967 | 79/80 |
| ksp/Tsp 8 | .00942910→.00452195 (−52.0%) | .00653258→.00135387 | 80/80 |

Overall 254/260, 22/26 full cells; remaining continuum miss and low-Vth optimism/false selection failures forbid unconditional adoption. Old10 continuum false selection .47702→.08447%, regret .009395→.003841%, safe optimum82.794→83.097%; missed feasible .002094→.002172% slight worsening. Lg×Tis one miss; spacer no misses. Not true circuit yield. All 26 independent second replay byte-identical. New spacer-tail isotropic vs B alone improved IV/CV/p95 but strict83/88 due ksp false-selection and p_Tsp_high did not achieve p95 improvement requirement.

## 3. Why target threshold, and what did NOT work
Bias family diagnosis on original10: B_RBF compound error includes 41.0% half-gate IdVd, 41.4% IdVg; half-gate MARE .32761%. Held-label-only oracle replacing Vt0 reduced composite 87.85%; using true held Ioff with other six predicted CP lowered .013324→.001655 (87.58%), half-gate .32761→.02493%. These are unavailable oracle ceilings, not trained model performance. Other-component corrections at most small gains. Main remaining bottleneck is Vt0 target prediction, especially high Vth.

- Fixed support-distance taper: exact 18 view prior baseline fingerprints, 3,010 memberships; gates191/198 isotropic→186/198, composite +13.1%, p95 +14.4%, optimism +24.4%. Distance alone does not flag harmful corrections.
- Train-only random inner calibration gate: all 18 bins allowed RBF and exactly reproduced prior failed 2/66 gates. Distance-bin inner calibration does not capture joint-region shift.
- Nominal dual-endpoint Ion/Ioff projection physically valid but predicted Ion and full I–V/decision worsened: hybrid composite +7.02%, held current anchor worse. 0/10 full pass.
- Cgg endpoint projection physically valid but worsened every view; hybrid CV .0004073→.0012997, 0/10 passes, I–V unchanged. Existing full-curve extraction stronger.
- Direct recovered log-Vt0 cubic+KRR: composite .107297 and half-Vg MARE3.0518%, versus .013324 and .3276% B_RBF; fails. Physical parameterization/target matters, not merely use threshold oracle to pick direct log regression.
- Mid-bias anchor: 3 unreachable targets across 2 cells, HOLD; other 8 cells even own mid-bias error worse, blend worse; no promotion.
- Train-only anisotropic residual based on latent ridge gradient RMS, fixed λ and median metric length: old10 composite .013324→.007131 (−46.5%), p95 .015951→.010362; improved average but 105/110 vs B, 104/110 vs isotropic, misses worsen. OOF80/80 alone not enough. Retain as alternative, do not combine/tune.

## 4. Engineering transfer so far
Full-data offset adapter independently fit and compare nominal curves: bitwise CP/58 curve parity on 2,400 training and 600 provided geometry-only inputs (no hidden labels), other CP bitwise equal to B, no invalid/monotonic/cross-bias failures, reverse/chunk and broadcast parity. Additive dVt/zvt applied only after threshold construction. Retain all seven provided geometries marked process-nonlegal in input-only export, do not drop rows.

Fixed six Task4 candidates old exact B_RBF vs offset: model-conditional raw pass1/6 both resolutions, speed5/6, support6/6; stressed0/6. Mean delay difference +.00110 ps; risk differences small without acceptance frontier change. Observed wall 13.49→2.06 s with no nested inversion, ~6.56× vs exact hybrid on this run. No true simulation, candidate search or speed guarantee. Task2 7/7 numeric, same delay sign and rank, nominal6/7 HOLD: Tsh +56.54 µV over .50 and endpoint leak excess .18211%, not a solver tolerance issue. Task3 same eight group folds, 6,400 observed draws: SD Vtsat MARE9.28597→9.29819%, RMSE3.04492→3.04534mV; variability improvement not established. No circuit adoption or official score.

- Fixed five prior immutable logic proposals: raw+speed+support 5/5 and stressed 0/5 unchanged at both resolutions; q4096 mean raw .74695→.74856%, stressed 1.6270→1.6339%, 4/5 increases, no threshold flips. Exact hybrid vs offset Q4096 risk calculation ~7.05–7.48× faster on one run (not the intrinsic accelerator comparator); max delay change .00563 ps. No actual MC.
- Fixed 480 SRAM shapes, both prior variance settings: prior B_RBF fingerprints exact, strict0/480 and paired-gain0 remain, mean WM6 changes −.05588/−.06290 mV. Raw point FD diagnostic kit0→0, R19 6→6, not official median or safety. No frontier gain.
- Private checkpoint-only artifact created and independently replayed: 600×70 CSV, base + scalar model NPZ, no pickle and validated digests; fresh export ~.31–.34 s, byte-identical extracted bundle replay. Private weights, standardized supports and output CSV are not published. Alternative not final submission.

- Task6 fixed WAC restricted depth-head transfer: only nominal Vt0 changed, archived other CP exact. Four depth-view Ion MARE .193411→.183873%, log-Ioff .00303599→.00026687 (−91.21%), supplied-noisy self-polarity delay proxy 1.390164→1.376929% (−.95%). All 56/56 comparison gates over 8 views, no actual FO3 depth ranking or candidate change; R4 preserved.

## 5. Practical continuation
Prioritize offset as strongest **nominal prediction alternative**, preserve frozen B/B_RBF and historical R11/R19/R4. Direct equal-condition R11 artifact/split and independent true evaluator evidence still absent. New nominal gains cannot be converted into circuit risk or actual score claims. A fixed same-candidate validation and engineering-only private export can be provided without implying final selection. Do not relax strict guard or publish raw kit, weights, candidate coordinates, per-device labels or prediction CSV. No official submission.
