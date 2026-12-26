# WAC common-RMS TabM: symmetric training-depth sample weighting

**Decision: reject this weighting recipe; retain unweighted common-RMS model (still adoption HOLD).** It does not resolve the high-depth Ion error gap. All eight held Ion errors were higher than the exact matched unweighted replay, so no further search along this weighting strength is justified using current repeated views.

## Exact controlled setup
Motivation: existing common-RMS network lags direct RBF mostly at high-depth, while low-depth beats it. Symmetric train-only emphasis tests extending the model's fit priority to both ends rather than using held results to favor one end. On each 640 actual supplied WAC training depth values, average midrank empirical quantile u=(rank−.5)/640. Raw sample weight 1+2|2u−1|, divide by train mean. Observed min/max .50156/1.49844, mean1. Weights computed from TRAIN depth only, no labels/test. Multiply mean normalized SmoothL1 member/target loss per sample before batch mean; control same ordinary unweighted Huber. Both use same previously frozen nominal carrier/core/shares, log Rs/Cint/Cside residual target, common RMS scale from train target SDs, same features, depth anchor, official TabM0.0.3 small k8 width32 blocks2 dropout0, LR .002 AdamW WD.0003, batch128, epochs256, exact matched seeds/batch order (prior common-RMS training recipe). 16 fits across 8 historical 640/160 development views, CPU1, immutable input/source parity and atomic receipts. Unweighted arm matches all archived common-RMS metrics exactly; restricted and direct RBF old-control metric parity exactly zero. All depth-zero, finite positive current, core/share/total closure assertions pass. No nominal training, simulated learner labels, held-tuned weighting, or candidate selection.

## Held mean outcomes (Ion MARE %)
| Group | unweighted | depth weighted | relative change |
|---|---:|---:|---:|
| low-depth2 | .0305143 | .0310429 | +1.73% |
| high-depth2 | .1324324 | .1362670 | +2.90% |
| depth4 | .0814733 | .0836550 | +2.68% |
| hash4 | .0644382 | .0695902 | +8.00% |
| all8 | .0729557 | .0766226 | +5.03% |

All individual Ion error changes worsen (+.27% to +11.07%). Ioff log MAE effectively unchanged (all8 +.014% relative). All five pooled CP proxy metrics also slightly worsen (Rs +.35%, Cside +.69%, Cint +.49%, Ieff +.16%, self-polarity delay +.18%). Prelocked target depth4 >=10% Ion improvement FAIL; low-depth 18/18 strong controls retained and Ioff nonharm passes, but matched per-cell nonharm 53/56 fails (3 Ion failures on hash views). Original strong-control noharm 66/72 vs unweighted 67/72, unchanged pooled 2/4, original gate FAIL.

The practical failure is specifically this fixed sample-weighting treatment on these reused views. It does not prove all boundary-aware methods or all loss weighting are ineffective. But within present evidence, best common-RMS unweighted model remains the stronger tested recipe. High-depth generalization is unresolved; no official score, actual circuit/safety or physical identification claims; independent evidence required. No further retrospective weight/tuning sweep.
