# WAC three-total TabM: matched physical-log loss scaling ablation

**Decision: research gain, HOLD for adoption.** Equal physical-log target scaling reduces observed Ion error in *every* held development view without material degradation in any other metric relative to the exact matched standardized-loss control. This is a controlled training recipe improvement, not yet a method that dominates both existing comparators. No actual evaluator or circuit label access.

## Exactly matched setup
Pre-output change only the three log residual scales: control per-target population SD (s_j) from outer TRAIN; treatment common positive (s=\sqrt{\sum_j s_j^2/3}). Both train the same normalized SmoothL1(beta=.5) on actual WAC TRAIN residual total Rs, Cint, Cside, use scaled output at inference, same frozen carrier/share reconstruction, feature scaling, depth anchor, exact core, small official TabM 0.0.3 k8 width32 blocks2 dropout0 AdamW LR.002 WD.0003 batch128 epoch256, per-panel identical seed and minibatch order. Shared scale makes the three physical log errors equally weighted and same physical Huber cutoff; log approximates relative total error for sufficiently small residuals, not exact relative current error. Change includes target representation and implied robust loss/gradient scaling; no claim to isolate a formal mechanism. No tuning/inner selection; previous small Huber@256 was selected on all 8 outer-train-only inner loops. New ablation refit *both* arms on each unchanged 640 train/160 held outer panel. 16 fits CPU1 thread, atomic receipts, all source/content unchanged. Standardized control replays archived extended TabM aggregate exactly (parity max zero all metrics/all8), both original comparator parities zero, all frozen intrinsic and aggregate/share/zero-depth validity checks pass. Reused development panels, not independent confirmation.

## Held all8 equal-panel means
| model | Ion MARE (%) | Ioff abs-log MAE |
|---|---:|---:|
| restricted | .215707885 | .000261979624 |
| direct RBF endpoints | .061162330 | .003754051930 |
| standardized TabM, matched replay | .088753437 | .000261360948 |
| shared-RMS-scale TabM | .072955748 | .000261346920 |

Compared to standardized: Ion −17.7995% pooled (depth4 −10.8335%, hash4 −25.1891%); all8 individual views improve from −2.98% to −38.83%. Ioff −.00537% effectively unchanged; five pooled CP/proxy errors also lower (Rs −3.04%, Cside −1.39%, Cint −3.06%, Ieff −.77%, self-polarity delay −.54%). All56 cells vs standardized noharm pass. Compared to restricted Ion −66.18% and Ioff −.2415%; relative to direct RBF Ion +19.28%, Ioff −93.04%. Strict original pooled gates 2/4 unchanged; cells 67/72 (baseline 65/72), five direct-RBF Ion failures only. New prelocked scale relevance gate fails because required >=5% Ioff gain not met despite all56 noharm and material Ion improvement. No deployment, no real FO3/safety score claim.

## Mechanistic interpretation (diagnostic)
Train-only relative scales Sj/common RMS, range/mean: Rs 1.507–1.523 /1.517, Cint .206–.260/.231, Cside .789–.813/.803. Per-target standardization can heavily reweight comparatively small-spread Cint errors relative to log-Rs. A common scale assigns equal loss scaling and robust cutoff to physical log errors, removing that arbitrary variance-driven disparity. Improved Rs error and Ion MARE are compatible with this explanation, but we did not test current attribution/gradients or establish causal physics. Ioff is dominated by frozen intrinsic CP in this model, so negligible Ioff effect is plausible, not a proof. Importantly, smaller Cint weight did not cause material held Cint degradation (pooled −3.06%, noharm all8).

No hidden/test, simulated learner labels, candidate selection, nominal fitting, physical parasitic identification, real circuit accuracy or official score. Preserve positive result and exact training recipe; further generalization must use fresh independent evidence rather than selecting indefinitely on these views.
