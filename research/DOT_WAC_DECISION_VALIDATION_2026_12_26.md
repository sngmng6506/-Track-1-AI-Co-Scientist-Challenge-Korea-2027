# 2026-12-26 — WAC component modeling, score-proxy ranking and counterexample to accuracy-only selection

**Decision:** no Task6 candidate/model replacement. The current restricted B improves observed current and noisy component prediction; full anchor better preserves rankings in this limited self-polarity proxy. More generic model tuning does not warrant promotion without true same-context FO3 labels or exact R4 replay. Retain all meaningful positive/negative results.

## 1. Same depth blocks: simpler mechanisms and aggregate targets
Four fixed q20/q80 WAC cells (640 held memberships), same archive masks, no tuning. Equal-cell MARE (%) for extracted noisy CP totals and derived proxies:
| Model | Rs | Cside | Cint | Ieff (proxy) | Self-polarity delay (proxy) |
|---|---:|---:|---:|---:|---:|
| Individual CP cubic | 1.6261 | 1.4388 | 2.1716 | 1.9331 | 2.2180 |
| Direct aggregate cubic | 1.5942 | 1.4156 | 2.1716 | 1.7563 | 2.0072 |
| Direct aggregate RBF | 1.7689 | 1.6007 | 2.3736 | 2.0232 | 2.3216 |
| Restricted nominal B anchor | 1.3275 | 1.3047 | 1.3141 | 1.0972 | 1.3902 |
| Four-scalar wrapped-area mechanistic | 2.0519 | 4.9394 | 1.2265 | 1.1361 | 2.4990 |

Aggregate cubic only modestly improves vs individual; does not pass preset 5% practical gates, RBF worse on supplied noisy CP labels. Restricted B also uses separate full nominal curve data, not an equal-data superiority claim. Mechanistic positive saturating R/cap growth hypothesis fails all four cells; component shares of B are not individually identified, e.g. fixed Rx high error. Do not tune another arbitrary formula solely to win.

Separability ablation 3 depth features vs prior 27 geometry-interaction features, same 8 views: full separable gates 41/56, restricted 31/56, 0/8 full-cell gates pass for both. Restricted Ion MARE .2233→.3825%, Rs1.4347→2.0084%, delay proxy1.4026→1.4515%; Ioff basically unchanged. Geometry interaction matters for supplied resistance response. Descriptive intrinsic encoded residual depth-bin medians small relative to resistance components but nominal bias/noisy CP confound; no true intrinsic invariance claim.

Physical total projection + observed current endpoints: all valid, kit closure≤1.89e−8 decades; cubic totals with same head are effectively redundant with previous physical WAC head (proxy 1.48633→1.48610%). RBF totals and RBF endpoints improve Ioff .006538→.004790, Ion .000358→.000327 log decades but worsen noisy-CP self-delay proxy to 1.54440%, all four gates fail. This additional controlled counterexample argues against optimizing only observed point currents. No true circuit measurements.

## 2. Source of observed proxy error (not actual circuit error)
For fixed 640 held rows, one-at-a-time substitute known **supplied noisy** component groups into predictions. Direct vs restricted delay-proxy MARE 2.2180/1.3902%; supplied Ieff oracle substitution reduces to .9980/.7647%, Cside to 2.1319/1.1935%, Cint to 2.0339/1.3138%, Rs-only to 2.1571/1.3111%. Substitutions overlap (Rs affects Ieff), so do not sum reductions. Three nonoverlapping groups' Shapley log-MSE contributions: Cint/Cside/Ieff =12.35/9.73/77.92% direct, 12.15/23.12/64.73% restricted. Ieff remains dominant, Cside gains importance after better prediction. Supplied CP versus observed current labels show Ion MARE1.03%, Ioff5.69%; hypothetical iid centered log-CP noise of 1/2% gives first-order proxy RMS1.30/2.60%, not a proven irreducible floor or actual error bound.

## 3. Practical paired ranking diagnostic
Existing 53 primary near-matched pairs (28 n,25 p; 106 held rows excluded from WAC fits; stricter 4+4 pairs abstain). Geometry mismatch remains substantial, so not an isolated depth effect. Reference is **kit self-polarity delay proxy computed from supplied noisy CPs**, not an actual inverter or true FO3. Higher-depth proxy faster in only 25/53; only 1 near tie within .3%.
| Model | correct proxy ranks /53 | mean two-choice proxy regret | >0.3% proxy-loss count |
|---|---:|---:|---:|
| No-depth B | 49 | .15698% | 3 |
| Direct CP | 48 | .20000% | 4 |
| Full anchored CP | 51 | .01418% | 1 |
| Restricted anchor | 50 | .13493% | 2 |
| Observed Ion alone (nondeployable diagnostic) | 33 | 2.47670% | 19 |

Restricted wins vs full on p, loses all four rank/relative-error gates vs full on n. Even improved endpoint prediction does not guarantee better design choice. Direct score-component RBF reaches 51/53, 1 material proxy error, but p loss and both delta MAEs worse; mean loss .02912% vs .01418% full. Both simple and RBF objective heads fail overall gate. Independent run reproduced exactly all rank/score-head fields. Full vs restricted only 2 solely-correct vs 1 solely-correct (paired McNemar descriptive p=1.0; assumptions of an independent prospective pair population not established); difference rests on very few pairs, not grounds for model replacement.

### Alternative proxy-reference sensitivity (one predetermined diagnostic)
Compute hypothetical Ieff*=supplied CP Ieff×(provided observed Ion / supplied CP Ion). This is a diagnostic scale correction, not known true Ieff. Reference order changes 4/53 pairs (3 had original proxy gap >.3%). Full remains 51/53, restricted drops 50→48/53, full mean proxy regret .00916%, restricted .09554%; proxy material losses full1, restricted4. Independence and true FO3 still absent. Two proxy definitions agree on warning against current-accuracy-only promotion, not on true winners.

### Agreement-only screening, not certification
On original proxy, full+restricted agreement accepts 50/53 (94.34%), 49 correct/1 wrong, abstains3 (2 full-correct,1 full-wrong), conditional mean two-choice proxy regret .004899%, material proxy losses0. Full alone 53/53 accepted,51 correct/2 wrong, .014182%, material1. Three-way unanimity accepts47/53,46 correct/1 wrong, abstains6, conditional .005212%, material0. Pooled tradeoff promising for **future prioritization of independent verification**, not a statistical guarantee or proof superiority (n conditional mean worsens slightly; very small failure count). No actual candidate replaced.

## 4. Decision and future gate
The kit computes delay from load and effective drive: Ion alone is not Ieff. This outcome matches prior decision-focused learning, circuit-device co-modeling and Ieff literature, not a new universal discovery. Document a task-specific validation pipeline: separate observed prediction and objective-ranking metrics; if genuine independent evaluator access is available, freeze R4 and one alternative and compare their chosen depths at the 15 official contexts, plus independent reference depth grid only if claiming grid regret. Exact R4/R11 artifacts and historical candidate/MC records remain unavailable. Until then report only observed device performance and model-conditional proxy checks; prioritize plan and acquisition rather than repeated architecture searches. No TCAD, real silicon, hidden labels, official score, new MC or submission.
