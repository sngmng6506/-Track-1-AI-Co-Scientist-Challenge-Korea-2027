# SRAM fixed-stencil transfer of input-work-function anchored threshold

**Negative transfer; no change to existing Task5 portfolio.** Same previous 32 nominal shapes ×3 area reductions (2.5%, 3.5%, 5%) ×5 width designs, exactly 480 cells and 24,000 deterministic standardized local FD scenarios per arm and AVT convention. No new MC, search or geometry adjustment. B archived unchanged; re-evaluated B_RBF all aggregate fields excluding wall time have maximum absolute discrepancy exactly 0 in both AVT conventions. Offset strict physical/evaluation checks passed all fixed points.

| AVT mode, model | Maximum WM6 by area (mV) | Strict basic / paired pass |
|---|---|---|
| kit_area B_RBF | −13.7560, −24.0199, −41.8939 | 0/480, 0/384 |
| kit_area offset_RBF | −13.7844, −24.0341, −41.8960 | 0/480, 0/384 |
| R19 reported B_RBF | 5.33367, −4.42294, −21.39391 | 0/480, 0/384 |
| R19 reported offset_RBF | 5.29609, −4.44782, −21.40068 | 0/480, 0/384 |

Original development gates (8mV for RM6 and WM6, 31µA nominal Iread, 2.5% area and 3mV paired gain) unchanged. Average offset-minus-hybrid changes: kit_area WM6 −.055884mV, RM6 −.049964mV; alternative −.062902mV, −.058076mV. Nominal Iread −.001804µA, all 480 remain ≥31µA. Separate descriptive relaxed *point-proxy* check (FD RM6/WM6≥0 and nominal Iread≥30µA) gives kit 0→0 and alternative 6→6; it is not the official random-population median or actual circuit safety. No improvement in the existing strict feasibility frontier, and no official score, new candidate, actual circuit/TCAD result.

Reproduce from existing authorized kit layout: `python vt_offset_sram/vt_offset_sram.py kit_area` and `python vt_offset_sram/vt_offset_sram.py r19_reported`; requires previous exact B_RBF transfer aggregate and offset adapter source. Public aggregates contain only aggregate metrics and hashes (no row geometries, output arrays or fit artifacts). 
