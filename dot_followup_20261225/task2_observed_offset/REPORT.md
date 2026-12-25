# Task2 observed directional responses: numerical gain, decision HOLD

## Matched contract
Exact prior geometry-only matching of seven official knob directions plus high-Vth Tsh (n/p separately); both endpoints legal, target .5–1.5 official step, normalized nuisance max .15 and L2 .25 and ≤ normalized target. Greedy pair selection deterministic and disjoint within cells, minimum 10 pairs. All 16 prior candidate counts and diagnostics reproduce; same 13 qualified cells, 206 memberships and 177 n/198 p held unique endpoints (1023 n/1002 p train). n logN (7), high-Vth Tsh n/p (2/6) remain insufficient and are not extrapolated. Pair digest frozen before labels or model outcomes. Unique held ID and exact geometry disjoint from each fit; geometry-only held model input. Legacy anchor/B and new B archived cell secant metrics matched exactly (max absolute discrepancy 0.0). Fixed B/B_RBF/offset_cubic/offset_RBF models with no parameter changes.

Observed and predicted signed finite secants use the exact provided log Ioff point and log effective-current PROXY, averaging gate-.65 drain-.325 linear interpolation from .279/.371 and exact gate-.325 drain-.65 current. This is the identical prior proxy, not actual Ieff or FO3 delay. Nuisance displacement can approach target magnitude and multiple cell memberships share endpoints; the secants do not isolate causal knob effects, cannot be treated as independent and do not establish real iso-leak Task2 truth.

## Results
| Fixed arm | log Ioff equal-cell secant MAE (decade) | log Ieff proxy equal-cell MAE (decade) | Correct leakage signs | Correct drive signs |
|---|---:|---:|---:|---:|
| B | .002113262 | .000213266 | 206/206 | 206/206 |
| B_RBF | .001324528 | .000139275 | 206/206 | 206/206 |
| offset_cubic | .000399946 | .000092468 | 206/206 | 206/206 |
| offset_RBF | .000240636 | .000086110 | 206/206 | 206/206 |

Offset_RBF vs B_RBF: 81.83% leakage and 38.18% drive proxy equal-cell MAE reduction, p95 pooled membership error from .003725415→.000629489 and .000353444→.000230367 respectively. 179/206 leakage and 135/206 drive memberships improve, while 27 and 71 worsen. Leakage MAE improves in all 13 cells; drive in 12, with p-ksp slightly worsening 1.48% (within prelocked 5% noninferiority). Both B and B_RBF comparisons pass all 16/16 numerical checks (equal-cell ≥10% reduction, cell noninferiority, sign nonloss per cell and pooled). The archived B and new baseline B_RBF already have saturated direction signs; no direction classification benefit, official Task2 accuracy, same-leak optimum or true delay advantage is established. Positive evidence is more faithful observed finite-device characteristic changes under the calibrated nominal model, not circuit-level adoption.

Reproduced exact full aggregate in a second fresh process, and recomputed equal-cell means/sign totals, all matched. No new tuning, true MC, candidate, hidden score or push. Preserve only code, aggregate/lock and checks; no device IDs, raw observations, predictions or fitted parameters published.
