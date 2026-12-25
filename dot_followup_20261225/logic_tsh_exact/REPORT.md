# Exact nominal iso-leak Tsh −0.5 nm — low-gate benefit but net drive loss (STOP)

One independently motivated, fixed thinning intervention tested on all 16 previous risk-first shapes; no alternative geometry/dose, optimizer, threshold clamp or candidate selection. Twelve nominally legal and four illegal thinnings. All 12 legal cases gave valid 17-node strictly monotone shared-threshold grid and unique bracket, 28-step bisection, full model circuit outputs and 13-node delay proxy in both frozen carriers. Maximum own-model log leak mismatch on class-supported pairs 9.37e−10, no invalid midpoints or missing brackets. After analytical support recheck, 11 original A and 6 original B cases retain support. Existing original risk/speed results and class/best-worst-model delay fingerprints untouched.

The n/p workfunction input is shared within each carrier. Each carrier root matches its OWN original nominal aggregate leak; no hidden reference or leakage-risk calibration. Exact roots differ by on average .0625mV (range .0054–.1195mV on the 11 A cases); the cross-transfer of offset root unchanged to B_RBF has mean absolute log-leak mismatch .002104 and maximum .003967 (~.40%), and no speed pass. Therefore root agreement is a local model consistency check, not identical true leak at a single physical design.

| Mean paired change, offset_RBF | Class A (11) | Class B (6) |
|---|---:|---:|
| shared input Vth0 | −22.53 mV | −21.82 mV |
| n/p subthreshold slope SS | −1.25% / −1.25% | −1.24% / −1.24% |
| n/p DIBL | −9.87% / −9.86% | −9.16% / −9.15% |
| n/p compact K | −4.68% / −4.65% | −4.11% / −4.10% |
| n/p series resistance Rs | +.74% / +.90% | +.65% / +.80% |
| harmonic low-gate current | **+9.57%** | **+10.07%** |
| harmonic high-gate current | −1.51% | −1.03% |
| harmonic effective Ieff | **−.91%** | **−.50%** |
| CL | −.81% | −.80% |
| nominal delay | +.11% | −.30% |
| 13-node log-p99 delay proxy | +1.08% | +.29% |

Both B_RBF carrier and offset show virtually identical mean changes; low-gate increase reaches +11.63% maximum on class A, but each supported case has lower effective harmonic drive (both-model worst gain range −2.17% to −.12%). The reduced DIBL/SS permits lower fitted shared threshold at constant modeled nominal leak, but lower K and increased Rs accompany weaker high-gate drive. These are learned-model output associations, not independently isolated physical causes. Side-capacitance almost unchanged (class A −.0019% mean), CL reduction insufficient. The low-gate electrical improvement does not achieve a practical FO3 benefit because Ieff uses both bias currents, as anticipated by the local differential diagnostic.

Best new worst-model 13-node proxy 7.595898 ps (both classes). Across both carriers, 0 cases satisfy >=10% harmonic Ieff gain plus nonincrease CL; 0 cases meet each old speed cap at matched own-model nominal leak. The fixed transferred offset-root proxy also has 0 speed passes. Strict-gate advancement denied, so **no risk evaluation** or further dose/search. Same nominal leak is not same p99 risk: the 13-node delay proxy change is itself a first-order distribution approximation and actual leakage or silicon truth remains unknown. No candidate promotion, actual official score, TCAD or independent device evaluation claim.
