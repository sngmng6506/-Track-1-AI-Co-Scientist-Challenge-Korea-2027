# Composition-only auxiliary explanation: practical interpretation after held outcome

## Decision

The prelocked primary and separate interpretation-screening gates **pass**. This is a clear new positive result for predicting the **supplied reported/noisy component fractions**, and for reproducing reported component attribution conditional on the held labels' total. It does not establish new physical observability, unique true resistance/capacitance allocation, actual unseen component magnitudes, or a circuit model improvement. Keep as an auxiliary *description/interpretation result* separate from nominal carrier and WAC; no candidate/head/checkpoint adoption.

Independent review read primary source, lock and aggregate; source and lock SHA match. Code uses the fixed 5-fold ID hash with 960 train / 240 held per polarity, geometry-only prediction inputs; both scalers, polynomial feature transform and ridge are trained on train rows/fractions only. Actual held reported totals and target fractions enter scoring only. Never calls a checkpoint, kit simulator, MC or circuit output. All 4 primary >=20% MAF gates and 20/20 fold nondegradation guards passed. 

| polarity/budget | held fraction MAF pp, constant→quadratic | oracle-total component contrast MAE pp before→after | material sign correct before/after | unique material main component before/after |
|---|---:|---:|---:|---:|
| n Rs | 3.1198→.2756 | 2.8739→.06730 | 56→68/68 | 22→35/35 |
| p Rs | 3.4746→.2863 | 3.1080→.05414 | 58→73/73 | 20→34/34 |
| n Cside | 4.2221→.3776 | 3.9513→.06799 | 64→71/71 | 21→34/34 |
| p Cside | 4.0953→.3921 | 3.7837→.07050 | 67→75/75 | 21→33/33 |

Fraction MAF reductions 90.43–91.76%, oracle contrasts 97.66–98.28%. Largest individual MAF ratio of any component vs its corresponding scalar baseline .216 (< prelocked 1.05). All cells improve oracle contrast error by more than the prelocked supplemental 5%; material sign and dominant-component counts increase in each cell. Combined material sign 245/287→287/287; dominant component 84/136→136/136; strict pair magnitude order 292/420→413/420. Fold-wise fraction contrasts' material sign 0/267→267/267, dominant component 0/116→116/116. Counts are repeated fold×knob×budget memberships, not independently sampled causal effects. Global explanation criteria passed; no individual knob output included, so claim no exact new Tsp/Tis/logN/ksp direction or rank from this head alone. Their existing directly observed, adjusted noisy-CP trends remain the report's evidence.

No special claim for quadratic complexity: fixed linear ALR is competitive (both Cside cells slightly lower pooled fraction error than quadratic), all same oracle material signs and dominant-component counts, same aggregate oracle strict ranks 413/420. Quadratic prelocked primary is not posthoc-selected from comparators. The observed improvement is geometry-sensitive positive compositional prediction vs fixed mean shares, not demonstrated need for nonlinear model or new ALR methodology.

Reconstructed quadratic allocation retains 4,798/4,800 oracle totals bit exactly, remaining two within 1.11e−16 relative. Original totals remain exact by never replacing them; no new model input to kit. The floating exception reinforces the distinction between algebraic identity and exact compiled-state arithmetic. Prior R5 four null directions and R23 low-label failures unchanged. A component-specific WAC depth scaling stage can break nominal sum invariance if it consumes altered shares; such transfer is explicitly prohibited for this explanation-only result.

## Report wording

Observed component attribution is not determined by I–V/C–V curves alone: the provided model uses aggregate Rs/Cside. Fixed mean shares preserve total predictions but force fractional attribution. On the given nominal noisy reported-component labels, a geometry-only train-fold positive simplex head strongly improves held fraction estimates and held high/low allocation contrasts when the actual held totals are fixed to the same values for both methods. This is a useful empirical supplement for the official interpretation report's R/C mechanism discussion; direct supplied measured-*model* CP associations, not inferred unique physical CPs, remain the source of particular knob evidence. The new composition head is **not** fed to the nominal carrier, role-specific variability model, WAC model, optimizer or submission.

Additional interpretation aggregate in aggregate_public_safe.json. No added training, score, independent simulator, candidate or guard change.
