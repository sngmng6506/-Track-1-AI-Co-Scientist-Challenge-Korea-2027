# Access-gate width and the area–margin trade-off (independent checkpoint computation)

## Question and evidence
Same five frozen, input-supported designs previously rejected under nonlinear guide-model trials. Only the access transistor width is changed; the original shared geometry, pull-down and pull-up widths, variation laws, three AVT conventions, and four prespecified seeds remain fixed. Two alternatives were locked before evaluation, without searching any space. This is a synthetic competition starter-model computation; neither a new physically characterized design nor a hidden-scorer result. Missing old optimization archives preclude claims that no such design has ever been evaluated. The entrant's earlier promotion threshold of ≥2.5% area saving remains intact. Official kit endpoints report 0% saving → zero points, 5% saving → 100 for eligible designs; exceeding 5% is not illegal.

## What changed
|Area reduction vs. reference|Raw passes/tape-model-cell (60)|Strict passes/60|Cells passing raw on all 12 panels|Cells passing strict on all 12|Nominal NN-supported & raw-all-12 cells|
|---|---:|---:|---:|---:|---:|
|2.5% (frozen)|6|0|0/5|0/5|0/5|
|1.25%|40|27|0/5|0/5|0/5|
|0% (zero-point control)|55|42|2/5|0/5|1/5|

Raw = both mean-minus-six-population-formula tape SD margins ≥0 mV and tape median current ≥30 μA. Strict = ≥8 mV on both, ≥31 μA median; this describes only the circuit conditions, not the area qualification. Per-mode all-seed raw passes at 1.25%: kit-area 0/5, fitted geometry residual 5/5, adverse p95 stress 5/5. At 0%: respectively 2/5, 5/5, 5/5. Per-mode all-seed strict at 1.25%: 0/5, 3/5, 0/5; at 0%: 0/5, 5/5, 5/5. The raw failures at 1.25% are exclusively write-margin failures in kit-area. The behavior is strongly model dependent.

All 60 matched calls per alternative gain write margin (WM6) and median read current and lose read margin (RM6). At 1.25% saving: WM6 gains +13.06 to +19.37 mV, RM6 loses 3.31–3.64 mV; at zero saving: WM6 gains +24.34 to +35.39 mV, RM6 loses 6.54–7.18 mV. Opposing inverter voltage arrays are unchanged bit for bit. Nominal all-role NN support retained on 5, 5 and 3 of 5 cells in those three arms; that descriptive screen is not a circuit guarantee.

## Reliability and decision
A checksummed existing serialized offset-RBF estimator was loaded without fitting; the code verifies previous legacy input locks and the official area formula. Every comparison used all 2000 finite draws in the original supplied mismatch helper. Each of 60 baseline triplets exactly reproduced the stored legacy values, plus their geometric box-exit counts. All 120 changed-arm tape digests matched the baseline; all opposite-inverter voltages were bitwise identical, and absolute mean-change write-root/WM balance mismatch was <4e−18 V. The 4 × 3 combinations share designs and tapes and are not independent observations of physical yield. Sensitivity to AVT is substantial even when individual role geometries are supported.

Neither alternative meets the original area criterion; the only all-model all-seed raw survivors occur at the zero-point area endpoint. The partial-area effect demonstrates a reproducible conditional tradeoff rather than an adopted design, score estimate or evidence that the entire feasible set lacks a higher-scoring design. Preserve the strict guards; resolve propagation of mismatch and obtain independent organizer-compatible circuit outputs before promotion. Do not release private geometries, devices, cell records, model parameters or tape arrays.
