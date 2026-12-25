# Observed paired FO3 proxies: fidelity improves, decisions already saturated — STOP

## Scope
The committee provides sampled synthetic nominal single-device I–V/C–V curves, not true complementary FO3, shared-geometry inverter or circuit MC observations. Re-use precisely the prior 1,200 input-only one-to-one Hungarian n/p pairs, same five OOF folds (960 fit/240 held per polarity per fold) and train-only seven-knob transformation. All 2,400 rows used once, no output-dependent pairing. 1,166 pairs have both inputs nominal-legal and process_ok (233/233/232/233/235 per fold); the two devices' shared knobs may still differ, so none is asserted to represent an actual legal inverter. Use all pairs for timing/current accuracy and fixed individually legal subset only for nominal rank and shortlist proxy metrics. Same fixed B/B_RBF/offset-cubic/offset-RBF models; all 40 earlier archived per-fold curve metric dictionaries reproduced exactly, maximum 0.0. Initial run stopped on column-name formatting assertion before labels were processed or any model fit (0.650 not 0.65); corrected schema text, no changed experiment or endpoints.

The primary measured-input proxy is reconstructed from existing observed grid columns: Ieff averages the full-gate Id at VDD/2 via neighboring drain grid linear interpolation and the exact half-gate full-drain point. Observed Cgg endpoints yield capacitance contribution (1.5*Cgg_high+1.9*Cgg_low)/.85, derived algebraically from the kit load law 3*.7*Cint+8*Cside using approximate fully-off/on endpoint behavior. Add known Cj and wire cap, then tpd=VDD*cl*(1/Ieff_n+1/Ieff_p)/4. Nominal pair leakage uses average observed full-drain zero-gate current. Apply identical sampled-grid formulas to predicted curves. Alternate observed PCHIP current and supplied noisy extracted CP load are sensitivity diagnostics, not independent truths or uncertainty bounds. Exact model helper timing is a separate comparison.

## Paired nominal proxy accuracy
| Model | same-grid tpd MARE | p95 relative | pair Ioff log MAE (decades) | legal timing Kendall tau |
|---|---:|---:|---:|---:|
| B | .050416% | .131858% | .002658 | .9988722 |
| B_RBF | .033087% | .088924% | .001725 | .9991991 |
| offset_cubic | .022078% | .056400% | .000453 | .9994170 |
| offset_RBF | .020414% | .053332% | .000266 | .9994906 |

Offset_RBF vs B_RBF, nominal observed device Ieff proxy MARE falls .045685→.024906% (n) and .046613→.026357% (p); endpoint load term .008429→.006322% (n), .008785→.006760% (p). Composite delay proxy error falls 38.3%, and all 12 prelocked numerical and shortlist nonincrease gates pass against each baseline.

## But no further practical decision gain
At the fixed nominal average pair leakage caps (NOT p99 constraints), observed eligible pairs in the legal subset number 394 at 3 nA and 489 at 6 nA. B_RBF and offset_RBF both predict these sets perfectly, no false or missed eligible pairs. At both caps, both reproduce all 25/25 observed-primary-proxy top5 memberships over five folds, no unsafe or shortage and zero observed nominal regret. Older B gets 24/25 each and misses one true feasible pair at each cap. The B_RBF baseline is saturated under this finite artificial-pair proxy; offset-cubic misses one eligible 3nA pair yet matches all top picks.

The mean absolute relative primary-vs-PCHIP observed timing-proxy difference is .657969%, 51.9× the .012674 percentage-point timing MARE gain against B_RBF. Using supplied noisy extracted CP load changes primary proxy by .433267% on average (34.2× gain), and changes one observed oracle top5 membership at 3nA; PCHIP top5 unchanged. The exact learned-model helper versus observed primary timing has ~.812% MARE in every model; the exact-vs-sampled proxy shift itself ~.812%. Thus sampled-grid approximation and capacitance proxy choice dominate the incremental timing prediction gain. We cannot claim actual timing error or physical performance on this basis. This contrasts useful observed single-device curve fidelity with decision saturation and is not official Task2 equal-leak or Task4 p99 delay/risk evidence.

**STOP further artificial-pair proxy optimization; retain existing candidate/model decisions and strict guard unchanged.** Independent paired circuit-compatible observations/evaluator and historical actual R11/R4 archives remain missing. No submitted candidate, new circuit MC, physical measurements, actual score or true safety established.

Reproduction: observed_fo3.py, LOCK.md, INPUT_LOCK.sha256, PAIR_LEGAL_LOCK.json (only counts/hash), compact_summary.py. Source relies on prior OOF/observed write-root helpers and authorized private kit. Output includes only aggregates; no row IDs or geometry, predictions or model coefficients.

Verification: entire independent deterministic replay and compact regeneration byte-identical.
