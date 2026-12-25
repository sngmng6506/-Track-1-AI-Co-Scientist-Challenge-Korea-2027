# 2026-12-26 — WAC depth validation and mechanism-specific transfer

**Decision:** preserve existing R4 Task6 choice. New current-prediction and mechanism-selective transfer evidence is meaningful, but no hidden FO3 labels/true depth regret are available; do not promote, search official contexts again, or claim official score gain.

## 1. Input support and observed label agreement
WAC provided 800 unique geometry/depth rows per polarity, only one depth per geometry, no exact matched n/p geometry across observations. Official scoring contexts all lie beyond at least one empirical training min/max while still inside nominal spec bounds. Input-only normalized 8D support: zero of the 15 contexts per polarity has a neighbor in L2≤.25; even r=.5, no context with all five depth bins; compact kernel effective sample size median n=1.52,p=2.04 at train LOO 90% radius. Joint geometry+depth support is better (256/315 n and 263/315 p grid points within LOO q90); this is not proof global extrapolation fails or score is poor. The actual response/optimum at each reference geometry depends on smoothness assumptions. Observed supplied noisy CP applied to the kit reproduces current with n/p Ion MARE ~1.057/.984%, Ioff abs-log MAE .02428/.02377 decades. These scales cannot be equated with the official 0.3% mean regret zero-score endpoint.

## 2. Direct held current prediction, all fixed depth extremes
Four polarity×low/high q20/q80 depth blocks, each 640 fit/160 held, 640 distinct members. Official CompactNet (default shipped architecture), direct log cubic ridge and fixed residual Gaussian RBF, same split:
- Ion log MAE .01190566 → .00035765 → .00032692 decades.
- Ioff log MAE .14016417 → .00653824 → .00478997 (RBF vs baseline −96.58%; vs cubic −26.74%). Ioff direct RBF MARE 1.104% vs baseline 33.896%.
- All 19 fixed current-head gates passed per comparator; exact-byte replay. Does not provide Rc/Cside or coherent physical CP/FO3 response.

A separate WAC-only physics endpoint projection on ten overlapping views (1,412 memberships) fits a compact carrier and reconstructs predicted Ion/Ioff using Vt0,K only. Relative to noisy-CP cubic, Ioff log MAE .039353→.006222 (−84.19%), Ion .006051→.000362 (−94.01%); zero invalid or closure errors (max 1.83e−8 decades), other CPs unchanged. 9/10 full cells pass, p_joint absolute Ioff p95 guard +6.4% fails. All four depth blocks pass. Held endpoint agreement is not a verified curve or true FO3 response.

## 3. Observed response secants motivate separating physical effects
Prelocked disjoint geometry-near pairs with depth separation .25–.75, normalized nuisance L2≤.35, individual coordinate ≤.20, nuisance≤depth separation. n28,p25 pairs, independent fit excludes all 106 endpoints; stricter rule only four each, abstain. Pair shifts are confounded by other geometry (median nuisance/depth .521/.613); no isolated depth or causal interpretation.
- Deeper pair side: Rs decreased 53/53, Rc decreased 52/53, Cside increased 45/53; Ion increased 41/53.
- Depth-aware cubic versus depth-blind observed endpoint prediction: equal-pol logIon delta MAE .01779793→.00023324 (98.69%↓); sign 40/53→53/53. logIoff delta MAE .00207616→.00346796 (67.04%↑). Simply adding depth to every target is not uniformly beneficial.
- Holding other low-end compact parameters fixed and replacing Rs alone with supplied high-end Rs does not fully reproduce observed current differences. No matched FO3 labels.

## 4. Mechanism-restricted B transfer (new exploratory hypothesis)
Frozen nominal B fitted from its separate supplied curve data; train WAC residual in log compact coordinates with zero-depth anchor and simple w,w²,w³ × geometry features. First full residual on all CPs improved direct-CP cubic at the four held depth blocks: Ion MARE 1.4584%→.4693%, Ioff log MAE .042204→.013761, self-polarity derived delay error 2.2180→1.3913%. However p_high Rs and n/p_high Cside guard failures remain. Geometry-only B Ioff .003072 is better than learning unrestricted depth drift.

Post-result mechanism hypothesis (not independent confirmation): hold intrinsic compact Vt0,dibl,n,K to nominal B; residual allowed only in resistance/capacitance components. No hard monotonicity or depth optimum assumption. Four same depth blocks + original and new hash random folds, all from reused WAC population.
| Equal depth-view metric | Depth-blind B | Direct WAC CP | Full B residual | Restricted B residual |
|---|---:|---:|---:|---:|
| Ion MARE | 4.3412% | 1.4584% | .4693% | .1934% |
| Ioff log MAE | .00307175 | .04220422 | .01376123 | .00303599 |
| Rs MARE (noisy CP) | 22.6759% | 1.6261% | 1.3275% | 1.3275% |
| Cside MARE (noisy CP) | 9.5815% | 1.4388% | 1.3047% | 1.3047% |
| Self-polarity delay proxy (noisy CP, not actual INV) | 2.0131% | 2.2180% | 1.3913% | 1.3902% |

Restricted vs full residual: relative Ioff −77.94%, Ion −58.79%; all 56/56 diagnostic checks across 8 views pass, including new hash control. Exact no-depth correction, positive compact params. However the original direct-CP secondary failures in resistance/capacitance still remain (restricted changes neither), and delay-reference proxy is far noisier than the desired 0.3% actual optimum tolerance; error vs supplied noisy CP is not actual depth regret. The positive application-level result supports restricting WAC variation primarily to parasitics in this kit; not a universal semiconductor law or a new optimizer. Actual transfer to official depth rankings not established. No candidate adoption.

## 5. Practical next gate
FO3 tpd precisely depends on load capacitance and reciprocal effective drive, so Ion alone cannot choose depth. Literature already identifies contact resistance/capacitance tradeoffs (see source note). To compare actual solutions, need authorized paired n/p independent-simulator results at fixed reference geometries and locked depths (old R4, new alternative, fixed grid if claiming grid regret); no such evaluator or old exact artifact is present. Do not repeat proxy optimization without fresh support. Retain useful endpoint and restricted transfer findings separately, with practical research-plan narrative focused on accurate physical component models, not invented safety or official score. No TCAD, hidden labels, new MC, official scoring, or final submission.
