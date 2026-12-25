# Task5 fixed-area geometry perturbation mechanism (2026-12-26)

## Locked diagnostic
Prior 32 fixed SRAM Sobol geometries × 3 area reductions, uniform width option preselected, 96 matched controls; widths and cell area held fixed. Ten one-axis common nominal geometry/input work-function perturbations with fixed signs/steps, no optimization. Existing OffsetCircuitModel and independent per-role 5-axis ±0.1σ FD stencil, first-order RM6/WM6 and nominal Iread, two frozen variance conventions. 480 historical archived aggregate fingerprint and 96 uniform control fingerprint match exactly (0.0) in both modes. Geometric legality: 909/960 pairs each mode, 51 input-illegal endpoints excluded without clipping; all 909 legal computations finite. 50,250 new diagnostic FD scenarios per mode, including control 96×50 and 909×50 (not new simulator MC).

| Mode | Controls strict / raw point proxy | ≥3mV balanced improvement + RM6/Iread nonworse | strict paired |
|---|---:|---:|---:|
| kit_area | 0 / 0 of 96 | 0/909 | 0/909 |
| R19 reported | 0 / 2 of 96 | 0/909 | 0/909 |

## Mechanism
- Lg +0.25nm improves balanced margin ≥3mV in 28/90 kit-area and 30/90 R19 legal pairs; max +5.00/+5.05mV and average RM6 +3.834/+3.846mV, WM6 +2.214/+2.259mV. However, nominal Iread falls in all 90 (mean −1.336µA, reductions .882–1.784µA) in both modes. Therefore no qualifying balanced gain without worsening reading.
- Tsp −0.25nm (90 legal pairs) improves both margins and nominal read current in all 90 in both variance conventions: mean balanced margin gain +.924/+ .962mV, min +.355/+ .365mV, max +1.631/+1.675mV; Iread mean gain +.676µA (range .319–1.304µA). RM6 mean +.818/+ .828mV; WM6 mean +.836/+ .889mV. This is favorable small local mechanism within model only, insufficient against fixed 3mV gate or absolute strict. No larger step, combined perturbation, or geometry promotion performed.
- Vth0 +5mV gives only +1.270/+1.400mV mean balanced gain, Iread worsens all 96 (−.845µA mean). None of remaining directions gives ≥3mV balanced gains.
- Across all tested directions the best absolute min(RM6,WM6) is −12.654mV kit-area and +6.201mV R19 (both Lg+, below unchanged 8mV strict guard). Raw point-proxy criteria 0mV/30µA yield no newly admissible pairs; 0 (kit-area), 2 (R19) existing legal comparator passes retained in every direction. This is NOT actual sample-based official RM6/WM6 or Iread median.

**Decision:** stop this fixed geometry perturbation screen, preserve original candidate family and guard. Favorable Tsp direction is a local model diagnostic only, not proven candidate, no extrapolation or new search. Actual SRAM hidden scoring/TCAD/independent circuit validation remain unavailable.

Reproduction: regenerate prior locked aggregates using authorized starter kit; run `python sram_geometry_mechanism.py kit_area` and `python sram_geometry_mechanism.py r19_reported` from same tree. No raw geometry, model weights, labels, or candidate CSV in public artifacts.

Independent second-process rerun reproduced both mode aggregate JSONs exactly excluding runtime (replay_check.json).
