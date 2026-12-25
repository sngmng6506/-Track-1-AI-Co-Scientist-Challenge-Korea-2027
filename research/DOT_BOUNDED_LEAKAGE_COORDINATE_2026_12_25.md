# Physically realizable leakage coordinate — fixed development study (2026-12-25)
Continues [direct leakage coordinate](DOT_PRACTICAL_LEAKAGE_COORDINATE_2026_12_25.md). Not a blind test, not silicon/official score, not R11 comparison, no new MC or candidate promotion. Preserve previous outcomes. Locked two candidates before evaluation, [plan](../dot_followup_20261225/bounded/PLAN_LOCK.md). A learns logistic-normalized log leakage within the predicted six-coordinate physical range; B instead uses a near-identity smooth interval map tau=.1 decade, learns its inverse-transformed observed training response. Train endpoints from recovered training CPs, held endpoints from predicted other six CPs. No held label leakage, no clipping, no saturation substitution, same cubic ridge and six views.

## Fixed six-view curve results
All 1,177 held row-view memberships valid (overlapping views). Against direct unbounded reference, A fails every one of the 18 IV/CV/p95 noninferiority checks; B passes all 18 plus 6 validity checks, and 20/20 original anchor curve checks. Two independent inverses (kit bisection vs intrinsic-q inverse) agree within 1.2e-8 aggregate, and separate parent replays agree. B selected by locked criterion because A fails.

| View | Cubic anchor IV | Direct IV | A IV | B IV |
|---|---:|---:|---:|---:|
| n lowW |.106830|.017419|.121255|.017366|
| n joint |.049289|.018155|.054956|.018071|
| n random |.072574|.011174|.083325|.011140|
| p lowW |.108270|.016293|.126083|.016264|
| p joint |.058654|.016555|.064542|.016513|
| p random |.098500|.014137|.113337|.014113|

B ratio to direct IV .99537–.99830, CV .99432–.99877, p95 off .99658–1.00002. All six other physical coordinates retained. B's practically significant result is preservation of direct learning accuracy, **not** tiny additional nominal metric improvement. Logistic A demonstrates feasibility alone can erase advantage. [A source](../dot_followup_20261225/bounded/logistic_pilot.py), [B source](../dot_followup_20261225/bounded/smooth_pilot.py).

## Device-level decision diagnostic
A continuum false 2.55191% (cubic 2.24161%), safe-opt 86.40324% (87.21790%), regret .13556% (.11612%), gate fail. B 50/54 optimal; 4 correct abstentions; no false/missed at grid. Continuous equal-view measure B safe-opt 93.151452%, false .955981%, missed .0117016% (n joint .0702095%, anchor zero), conditional regret .0131259%. All false masses decrease vs original cubic; strict no increased miss gate nevertheless fails. Preserve previous no-adoption guard. A separate posthoc diagnostic of fallback-only-if-no-eligible-selected could remove missed mass but adds one discrete false selection; not prospectively validated and not adopted. This is threshold sensitivity on repeated provided finite pools, not risk probability.

## Circuit adapter and bracket-only reachability
All-data [adapter](../dot_followup_20261225/practical/smooth_leakage_circuit_model.py) retains same six outputs; new train B IV n=.00954969,p=.01003754 (not holdout); all 2,400 training shapes strict and finite. Independent check other-six bitwise equal and shift after nominal inversion; max closure 5.33e-14 decade, roundtrip 1.78e-15. Scalar/broadcast and additive Vt sanity passed. Disable neither process variation nor guards. Previous exact 34 R19 nominal sample inaccessible and not claimed reproduced.

Frozen Task4 input reachability only: 125 process-legal original Sobol shapes ×17 Vth0 grid×256 nodes per polarity. Old direct unbounded n=156/544000 invalid, p=182/544000 invalid. B **zero** high, low, endpoint equality, nonfinite or strict log interval invalid over 1,088,000 perturbed input memberships plus 4,250 nominal input memberships. Closest upper log interval margin n .00113249, p .00056016 decades; relative current margin .00260427/.00128897. This is deterministic target-bracket reachability, **not zero probability of failure, not all possible perturbations**, not evidence that speed or p99 risk passes. Conditional solver under same old locked protocol and 240s cap is separate; report after completion rather than infer from this check.

## Fixed Task3 variance group-held compatibility
Same 4 folds each polarity, 20 held/60 calibration groups, 1,180 nominal rows per fold with held ID+geometry excluded; supplied sampled-40 SDs only. Same independent LS; no tuning/no additional MC. B 5120 deterministic inversions zero invalid; separate parent replay matches exactly. Pooled MARE old .09603215, unbounded .09294051, B .09293860; RMSE 3.122155/3.049862/3.049800mV. Per polarity n B .09451722, 2.911206mV; p .09135998, 3.182363mV. Fixed 1% noninferiority PASS both polarities, 5% MARE superiority gate FAIL. B roughly matches direct model, no incremental accuracy claim. [Reproduction](../dot_followup_20261225/practical/task3_smooth_replay.py).

## Scope and prior art
Constrained sigmoid/physics parameterization not itself new: [Chavez et al. 2023](https://doi.org/10.1016/j.sse.2023.108766), [HardNet 2026](https://arxiv.org/abs/2410.10807), and previously cited FoM extraction/DTCO papers. The concrete contribution is the engineering tradeoff between two observable parameterizations, nominal accuracy and physical-model reachability under precisely frozen perturbation inputs. Doesn't prove physical validity beyond assumed compact model, silicon feasibility, or actual contest objective advantage.
