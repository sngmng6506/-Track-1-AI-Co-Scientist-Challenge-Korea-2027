# Task5 SRAM: fixed local-variance decomposition, not a safety certificate

**Decision:** no new candidate; historical strict guard and both AVT conventions retained. Distinguish the dominant modeled variability mechanism from nominal margin/current weakness. Model local SD derives from fixed independent standardized finite differences, not measured variance, actual SRAM labels, population guarantee or official MC.

## Exact parity
Prior 480 fixed area/width geometries, identical 5 transistor roles × 5 local perturbations × centered ±0.1σ stencil (24,000 scenarios per AVT mode). Offset full-training model and supplied evaluator reproduce prior RM6/WM6 minima/maxima, mean SD, read-current summary, raw/strict and paired pass counts exactly (max fingerprint difference 0). Geometry derivatives reused across AVT modes because zvt=0; identical nominal CP checked bitwise. No new shape, seed, model fitting target, clipping or MC.

## Actual bottleneck within the model
Both modes: **480/480 nominal RM and WM ≥8mV and nominal Iread ≥31µA**, yet strict joint 0/480. All 480 lost due to 6σ penalty. WM6 passes 0/480 in both; RM6 passes 70/117 respectively. Median nominal RM116.508mV and WM107.574mV; mean FD SD:
| AVT setting | RM SD (mV) | WM SD (mV) |
|---|---:|---:|
| kit_area | 26.3667 | 29.4404 |
| r19_reported | 23.5173 | 26.7443 |

The following percentages are the mean over cells of each independent squared standardized derivative's share of total first-order variance. Not Shapley/causal attribution, and not the share of worst-case tail failure.

| Metric/mode | zvt (local threshold mismatch) | dLg | dW | dTsh | dTis |
|---|---:|---:|---:|---:|---:|
| RM kit_area |69.60|14.05|4.91|11.29|.16|
| RM R19 |61.87|17.62|6.14|14.17|.20|
| WM kit_area |61.14|14.31|12.25|12.11|.20|
| WM R19 |53.01|17.31|14.80|14.65|.24|

zvt is the dominant axis on **all480** cells in both metrics and both modes. Geometry remainder is nevertheless 30–38% RM, 39–47% WM. Top roles (mean shares kit/R19): RM opposite inverter PD2 37.73/36.67%, access PG31.13/31.62%, opposite PU2 26.81/26.62%; WM write-side PU35.14/36.63%, PD2 31.60/29.58%, PU2 21.61/20.68%, PG11.65/13.10%. Largest individual coordinate PD2/zvt for both metrics (RM28.02/24.50%; WM23.35/19.64%), followed in WM by PU/zvt18.34/16.28%, PU2/zvt16.72/14.78%. These reflect the exact supplied SRAM balance equations; the absence of a term per role (e.g. PD in write) is model structural, not learned device physics.

## Counterfactual variance budget diagnostic (NOT a design intervention)
Hold all nominal metrics and derivatives except selected variance-group contributions fixed. If algebraically set all zvt contributions to zero, strict joint passes185/480 (77,66,42 by area) in either AVT setting; **295/480 fail despite zero zvt** from geometry variance alone. If geometrical contributions all vanish instead, passes11/480 kit,102/480 R19. If all variance vanishes, 480/480 pass. Removal of the whole write-side PU role contribution gives 39/86 passes; its zvt term alone 7/30. These are hypothetical bounds within the additive FD variance surrogate, not allowed variation settings or actual improvements. PU and PU2 use the same width/design setting; cannot selectively delete one physical transistor's independent mismatch.

| Common hypothetical zvt derivative multiplier | strict passes kit | strict passes R19 |
|---|---:|---:|
|1.0|0|0|
|.9|0|7|
|.8|6|25|
|.7|19|43|
|.6|40|76|
|.5|79|103|
|0|185|185|

Among 185 cells that could pass by changing only zvt, median reduction required is 54.23% kit /45.94% R19 (best-case reduction17.42%/2.62%). Given fixed supplied variation law, none of these are actual permitted AVT/variation changes. Physical design direction suggested by this model only: improve the nominal margin-to-sensitivity balance, especially write-side pull-up/opposite-inverter threshold sensitivity, jointly with width/length/thickness geometry sensitivity at fixed area. Simply suppressing one axis nominally or tuning a variance coefficient is neither a justified model change nor a route to a real score. Distinguish from previous width-only search and actual MC needs.

LOCK.md, variance_diagnostics.py, public_summary.json are aggregate-only public-reproducible using authorized starterkit. Full aggregate local, no individual shape/gradient/model weights or hidden score. No candidate promoted.
