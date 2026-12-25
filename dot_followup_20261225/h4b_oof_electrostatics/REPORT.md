# H4b electrostatic prediction fidelity: positive observed-data result (not design improvement)
Same prior 2,400 nominal held observations and geometry-only fivefold OOF model fits, no new fit approach or hyperparameter. All 40 prior fold/polarity/arm results replay exactly (max abs difference 0). Fixed subgroups are all, high Vth0≥.45 V, thin Tsh≤5.5nm, joint high and thin. Compare actual supplied half-gate/full-drain current point, Ioff, high-gate interpolated proxy and measured FoM SS/DIBL. These synthetic nominal TRAIN labels are not measured matched-leak circuit results. All non-Vt0 CPs are bitwise equal across the four models by construction; hence SS/DIBL fidelity unchanged, not improved.

| Polarity/group | Held observations | B_RBF low-gate MARE | offset_RBF low-gate MARE | Relative reduction |
|---|---:|---:|---:|---:|
| n all | 1200 | .121276% | .029736% | 75.48% |
| p all | 1200 | .121358% | .027817% | 77.08% |
| n high Vth + thin Tsh | 61 | .267594% | .067666% | 74.71% |
| p high Vth + thin Tsh | 63 | .332850% | .051366% | 84.57% |

All 24 prelocked checks vs B/B_RBF pass. Supplied SS mean absolute error n/p all ~.00171/.00166 mV/dec and DIBL ~7.58e−6 /7.39e−6 V/V, unchanged for all heads. These FoMs are synthetic observations sharing the same data-generation assumptions, not proof of independent device parameter measurement accuracy. The target group is an input-only high-threshold/thin-sheet subset of nominal held data, not a physical matched control or new sample. The predictive improvement directly addresses the relevant bias point from H4a and supports using the existing offset head for further model-based checks. It does not establish that decreasing Tsh, achieving a new physical SS, or choosing a design actually improves matched-leak performance or p99 constraint. No candidate adoption or changed guard.
