# Work-function offset transfer to frozen WAC mechanism (2026-12-26)

Only change the nominal threshold predictor of the existing restricted WAC model to the full-training offset adapter. Fixed WAC mechanism, folds, training-only CP residual Ridge .1, zero-depth anchor, and Vt0/dibl/n/K frozen to nominal remain unchanged. Four depth + four old hash cells (1280 overlapping held memberships) all completed; old restricted metrics exactly reproduce archived numbers. Nominal/WAC input-table exact 8-geometry overlaps and design ID overlaps both zero in each polarity. Both nominal and final restricted non-Vt0 transformed CP bitwise identical across arms, zero-depth correction exactly zero, strict positive/finite CP/endpoint checks pass, no clipping. Held predictions from design inputs/depth only.

| equal-cell held metric | depth4 old→offset | hash4 old→offset |
|---|---:|---:|
| supplied observed Ion MARE (%) | .193411→.183873 | .253155→.247543 |
| supplied observed Ioff MAE (decades) | .003035987→.000266871 | .002629720→.000257088 |
| noisy CP Rs MARE (%) | 1.327471 (unchanged) | 1.541868 (unchanged) |
| noisy CP Cside MARE (%) | 1.304733 (unchanged) | 1.467624 (unchanged) |
| noisy CP Cint MARE (%) | 1.314054 (unchanged) | 1.176105 (unchanged) |
| noisy CP-derived Ieff proxy MARE (%) | 1.097227→1.089124 | 1.106492→1.106483 |
| noisy CP-derived self-polarity delay proxy MARE (%) | 1.390164→1.376929 | 1.414958→1.412026 |

Compared with old restricted model, in all eight cells observed Ioff log error falls by 88.5–93.3%, observed Ion error falls by 1.2–18.0%, self-polarity delay proxy error falls in 7/8 cells (n_random increases 0.97% relative, well under locked 5% noninferiority guard). All 56/56 comparison-only gates pass. Strong confirmation that the offset parametrization improves supplied-table nominal-to-WAC leakage prediction while preserving the preexisting parasitic model. The delay proxy gain is tiny relative to remaining proxy discrepancy; it is not observed complementary inverter FO3, true depth ranking or regret, and no claim about official WAC performance follows. No new depth search or candidate/model adoption. Do not repurpose this proxy comparison as an independent truth gate.
