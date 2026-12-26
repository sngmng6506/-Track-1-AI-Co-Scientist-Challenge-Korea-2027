# Independent static aggregate-only checks (26 Dec 2026)
Only the recorded public-safe aggregate JSONs and the support audit's byte comparison with its repeated aggregate were used. No private raw input rows, candidate geometry, model load, fit, simulator, MC, depth optimizer or external submission.

## Task1 support endpoint envelope
236 consistency checks across two polarities, two frozen models, two envelope strategies, folds and support bins:
fold/pooled counts, fold weighted mean margins and multipliers, bin weighted margins, miss fractions, calibration count complements. Every fixed portfolio role count sums to five. Aggregate/replay bytes equal; no independent per-row assignment or quantile reconstruction attempted in this static check.

Offset n: global→support misses 59→57, high18→5, low13→28, width+2.336151135%; p: 62→60, high17→5, low13→31, width+2.128950370%. High-bin calibration minimum n101/p83. Gate reconstruction exactly 4/5: only mean width nonincrease fails. High-bin redistribution 35/243→10/243, overall misses121/2400→117/2400. No fallback. HOLD, no prospective coverage or safety guarantee. Support roles count totals alone verified, not candidate geometry/assignment.

## WAC observed dose association
152 aggregate arithmetic checks: high-minus-low across recorded raw, standardized and augmented means; equal-size-fold pooling; 10^Δ percent changes; relative MAE changes; positive fold counts; ESS≤band counts; all primary flags and secondary Rs indicator. All4 p×recipe Ioff OOF MAE deteriorate, +3.785/+359.019/+0.975/+336.883%; quadratic propensity min fails both, quadratic ESS fails p, linear p Ioff contrast high–low +3.295% exceeds locked .01dec. Eight primary flag failures total. Ion adjusted high–low association +5.892% to +8.941%; 5/5 positive folds each, Rs decreases and Cside increases each. Aggregate internally consistent, but static verification did not independently reconstruct nuisance fits or pseudo-outcomes from row-level observations. FAIL/HOLD, not physical causation or proof of official design utility.
