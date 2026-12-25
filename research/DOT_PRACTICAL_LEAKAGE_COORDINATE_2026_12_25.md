# Practical follow-up: decision error localization and physical leakage-coordinate learning
2026-12-25. Development-only, provided training data; no blind evaluation, no actual silicon, new MC, candidate promotion or R11 comparison. Reused six fixed outer views, not independent replications. Raw kit, row-level predictions, model artifacts and submission coordinates remain private.

## 1. Which error matters to design decisions?
Hold fixed the finite geometry pools, predicted current ranking and leakage thresholds defined from train quantiles. Replace one coordinate by held truth only as an **impossible-at-deployment oracle diagnostic**, not a method. Equal view-weighted log-threshold continuum percentages:

| Model | Frozen safe-optimal | Oracle Ioff | Oracle Ion | Both |
|---|---:|---:|---:|---:|
| Cubic recovered |87.2179|93.2669|88.1424|94.5280|
| Strong full-H |88.2535|91.7437|90.8134|94.5280|

Oracle Ioff vs Ion gap 5.1245pp for cubic (locked 2pp criterion: leakage priority), .93035pp for strong full-H (mixed). Oracle Ioff eliminated selected infeasibility but oracle Ion slightly increased it in both cases. Effects not additive or causal; only finite-pool diagnostic. Independent disjoint winner-interval verification reproduced 1,056 cell statistics max abs 9.99e-16; separate log-domain replay likewise passed. Source [lock](../dot_followup_20261225/followup2/ORACLE_DECISION_LOCK.md), [reproduction](../dot_followup_20261225/followup2/oracle_decision.py).

## 2. Train-only cross-fit leakage padding — FAIL
Prespecified 5 inner folds for each outer training view; identical cubic fits (30 inner fits). Frozen 95th order statistic yields predicted Ioff ×1.0501–1.0712. Held underprediction fraction (equal-view) 49.982%→7.9916%; no conformal guarantee. Grid optimal/suboptimal/false/missed/abstain 45/4/2/0/3→37/13/0/0/4. Continuum false mass 2.24161→.02520%, missed 0→.12551%, safe optimal 87.21790→77.53949%, conditional regret .11612→.52476%. No materiality or safety certification claim: conservative gate fails due loss of objective and missed feasible instances, not retuned. Independent root replay and source audit confirmed all train-only fits/indices and fixed margin. [Lock](../dot_followup_20261225/followup2/CALIBRATION_LOCK.md) and [source](../dot_followup_20261225/followup2/calibration_audit.py). Pointwise calibration does not imply solution safety: [Thind et al. 2026](https://arxiv.org/abs/2611.10050), [Barber et al. 2021](https://doi.org/10.1214/20-AOS1965); cross-fit padding not their guarantee.

## 3. One directly learned observable coordinate + physical inverse — CURVE GATE PASS
Rather than modifying loss weights, train one cubic ridge head for the observed training logId(vg=0,vd=.65), base-10 A, on identical feature budget. Preserve all six remaining compact-parameter coordinates and train shares, invert kit off-current function on Vt0 in [1e-9,2] V by 48 bisections. Recompute all 58 points, including C–V, physically. Fixed curve gate locked before execution; no tuning or held labels used to infer candidate Vt0. 1,177 held row-view memberships (588 n, 589 p; reused), zero invalid, six other coordinates byte-identical, max target mismatch 5.33e-14 decade. Root replay numerically reproduced. Independent analytic intrinsic-q inversion also passed, aggregate deviations <=4.72e-9 IV, <=1.05e-8 p95 Ioff due kit finite solve approximation. First scalar-fit call had reshape error before candidate scored; only shape fixed.

| View | Anchor IV | New IV | IV reduction | Anchor p95 logIoff | New p95 logIoff |
|---|---:|---:|---:|---:|---:|
| n lowW | .106830 | .017419 |83.69%|.051865|.010272|
| n joint | .049289 | .018155 |63.17%|.045299|.027020|
| n random | .072574 | .011174 |84.60%|.036860|.007488|
| p lowW | .108270 | .016293 |84.95%|.056538|.008231|
| p joint | .058654 | .016555 |71.78%|.047503|.017626|
| p random | .098500 | .014137 |85.65%|.039133|.008157|

All 20 locked curve gates pass across 6 views (edge IV/p95/CV, random composite, validity); no global leakage tail deterioration as in prior full-H correction.

Decision grid 50/54 exact optimal, 4 correct abstentions (all 50 oracle-available correct), compared with 45/54, 4 suboptimal, 2 false, 3 correct abstentions before. Continuum, independent full replay:

| Metric (%) | Cubic recovered | New inverse |
|---|---:|---:|
| Safe optimal |87.21790|93.14922|
| Safe suboptimal |5.19001|.41792|
| False selected |2.24161|.95686|
| Missed feasible |0|.01171|
| Safe-conditional regret |.11612|.01315|

False selected mass declines in all six views; tiny n joint missed mass violates the previous strict **no increased missed-feasible** guard. Thus not zero-risk, curve gate pass, no final decision adoption by strict prior guard. 50/50 discrete result does not imply continuum perfect. R11 unavailable; no superior-to-R11 statement. This is an empirical matched-budget improvement to supplied held curves, not new generic compact model inversion theory. Closest precedent: [Li et al. 2022](https://doi.org/10.1088/1361-6641/ac836d) uses observed FoMs to extract compact parameters; [nanosheet DTCO 2021](https://doi.org/10.3390/electronics10020180) adjusts work function to target leakage. Here geometry predicts the observable, not held FoM injection.

[Locked method](../dot_followup_20261225/recovered/IOFF_INVERSE_LOCK.md) · [Reproduction](../dot_followup_20261225/recovered/ioff_inverse_pilot.py) · [Continuum](../dot_followup_20261225/followup2/inverse_frontier.py).

## Decision
Retain frozen R11/R19 options. Prioritize new leakage-coordinate method in further **fixed** matched physical validation; no MC/candidate replacement without old lineage and validated risk. Practical research contribution is reducing prediction and decision errors together while exposing remaining failure cases, not proof or forced paper novelty.

## 4. Circuit/variance transfer (fixed prior protocols, no new candidate or MC)
Full-data adapter fits 1,200 supplied nominal rows each polarity. Training descriptive only: n IV .06651669→.00957991, CV .00097813→.00019294, p95 off .03206882→.00559642; p IV .06522351→.01005337, CV .00098264→.00020880, off .03086995→.00624248. Geometry perturbation first, infer nominal CP at perturbed shape, then additive work-function/local Vt shifts; never undo the latter by re-inversion. Reject invalid target rather than clipping or resampling. Fixed two previously reported AVT modes are controlled comparators, not fitted outcomes. [Adapter](../dot_followup_20261225/practical/leakage_circuit_model.py).

Task3 group-held: same eight folds, 1,180 nominal rows per fold, 60 calibration/20 held groups each, all 160 provided 40-draw sample SDs, ±0.1 sigma geometry finite differences; same nonnegative area residual LS. 5,120 deterministic inversions zero invalid, max closure 5.33e-14 decades. n MARE 9.992201→9.452044%, RMSE 3.023432→2.911340mV; p 9.214229→9.136058%, RMSE 3.217851→3.182361mV. Pooled MARE 9.603215→9.294051% (3.2194% relative), RMSE 3.122155→3.049862mV. Noninferiority (1% allowed) PASS, prespecified >=5% pooled MARE improvement superiority FAIL. Same sampled SD target, not latent true sigma. No retuning.
Task4 conditional logic: unchanged locked solver, first grid point batch n 6,144 perturbation inputs, 8 targets exceed upper attainable current at positive Vt0 bracket. All 8 outside at least one training geometry bound. HOLD immediately, no risk result, no valid candidate claim or dropping. Nominal curve improvement does not guarantee physically realizable extrapolation.
Task5 SRAM: exactly prior 480 designs and 24,000 deterministic stencil scenarios per AVT regime, original shape/area/width variants unchanged; all valid. Zero basic feasible or paired passes in both regimes. R19-fixed AVT best WM6 2.5/3.5/5% area targets +5.5960/-4.1418/-21.1028mV → +5.3021/-4.4283/-21.3704mV; kit-area -13.4908/-23.7258/-41.5819 → -13.7759/-24.0216/-41.8613mV. All below 8mV guard; no adoption. Direct leakage improvement is not a demonstrated circuit optimization gain. Maintain STOP for this width mechanism.

## 5. Candidate portfolio solver scale (synthetic only)
[Scalable exact selector](../dot_followup_20261225/practical/portfolio_selector_scalable.py) and [tests](../dot_followup_20261225/practical/test_portfolio_selector_scalable.py). Identical profile compression keeps first k lex IDs, global-max witness bitmask DP, otherwise exact maxima-profile DP. 80 random small matrices compared across modes against exhaustive; all 14 original/new tests pass. 200 candidates×4 scenarios with attainable global maxima exact in 9,367 state transitions (vs 2.53565 billion combinations); 140×7 repeated-profile no witness case 35 retained, 5,166 transitions (vs 416.97 million combinations). Generic continuous case can exceed DP caps and refuses, no heuristic optimum claim. No real data optimization. Require external frozen scenario/candidate manifest because a wholly omitted scenario cannot be detected from CSV; archive historical cells only when same model/kit/variation/reference scoring contract. Missing/incomparable cannot be called failed or imputed. No actual candidate promotion.

**Next practical gate:** preserve large matched curve improvement, but resolve positivity/attainable Ioff under out-of-support geometry before using Task4/QMC. A future bounded observable coordinate can parameterize the admissible current interval intrinsically in training and decoding, not clamp posthoc; test against existing unbounded head under fixed folds and fixed perturbation inputs, and preserve other six coordinates. This is a proposed experiment, not a result. R11/MC archive remains needed for final comparison; no new blind evaluation, submission or purported score.

### Frozen Task4 bracket-only diagnostic
After HOLD, examined endpoint reachability only, not conditional risk and not continuation of the solver. All 125 process-legal shapes × 17 Vth0 levels: 2,125 nominal brackets per polarity valid. All same 256 deterministic perturbation points: n 156/544,000 (0.02868%, 22 shapes), p 182/544,000 (0.03346%, 25 shapes) exceed the kit's attainable off-current at Vt0=1e-9 V. All 338 invalid target currents also exceed the Vt0=0 evaluator; all perturbed geometries outside at least one training-box bound. None fail due below lower current bound/nonfinite result, none exceed absolute unrestricted current ceiling 4K VDD/(1+8KR). This isolates feasible-positive-Vt0 coordinate mismatch under extrapolation, rather than insufficient optimizer iterations. Do not clip, accept negative nominal Vt0, or censor draws. Independent agent diagnostic, no raw coordinates or code of bracket-only diagnostic published yet. Exact frozen SRAM source checksum 9cf516894a428273c46f974a1a957f8ff894bf5334529a60387e7cad7c9e1dc5; source transfer checksum failed, so SRAM replay aggregate is preserved without claiming verified public replay source. Original frozen conditional solver and new model adapter are public.

Task3 replay source [task3_direct_replay.py](../dot_followup_20261225/practical/task3_direct_replay.py) verified by separate parent rerun, identical pooled MARE/RMSE/proper score to agent results.
