# Fixed OOF interpretation fidelity on observed Vth0/Tsh strata
**Result: prelocked all-group screen fails (5/7 conditions pass); strong current-coefficient fidelity improvement, no new qualitative explanation recovered.** Not an independent model-selection result, hidden evaluation, causal finding or physical guarantee. The prelock predates new OOF endpoint outcomes; the observed stratum result was already known. No model fit/selection/candidate change; descriptive OLS only.

## Source and fidelity
Use exact fixed primary handoff 2400 unique nominal TRAIN rows, one fivefold held prediction from each fixed B_RBF and offset_RBF; all 14 input-source SHA256 and handoff CSV and key/fold-order hashes independently checked. Primary archive parity true (308/308 floats exact, 1154 counts/gates exact); independent geometry join and deterministic hash fold 240 each in each polarity. Actual embedded endpoints match exactly. Same observed log10 Id at Vg=.325/.65,Vd=.65 and Cgg Vg=.65,Vd=0, same three endpoints, all positive finite. Same four strata and support checks; n counts 711/239/189/61 and p708/250/179/63; all full and half support gates pass. Independent QR reproduction against prior observed normal-equation archive max absolute coefficient diff6.049e-15, robust SE6.553e-16, hash-half coefficients1.688e-14 and all contrast summaries3.050e-15, ranks/working gates exact. Both models assessed on same rows, common full-polarity SD and identical fixed adjustments.

## Equal-weight primary six nonstratifying factor errors
All errors in log10-response slope change per global-SD geometry contrast (not prediction or percent-current error). Slope cells 144 and adjacent-stratum contrasts 144. Relative reductions use paired B_RBF error denominator; tiny Cgg baseline makes its relative changes especially small in absolute terms.

| Polarity / endpoint | Slope MAE B_RBF -> offset_RBF | Reduction | Contrast MAE B_RBF -> offset_RBF | Reduction |
|---|---:|---:|---:|---:|
| all equal-weight | 4.838833e-5 -> 7.935025e-6 | 83.6014% | 7.188126e-5 -> 1.342029e-5 | 81.3299% |
| n low-gate Id | 1.190609e-4 -> 1.661666e-5 |86.0436%|1.788753e-4 -> 2.662497e-5|85.1153%|
| p low-gate Id | 1.357171e-4 -> 1.437760e-5 |89.4062%|1.991031e-4 -> 2.521431e-5|87.3361%|
| n high-gate Id |1.290308e-5 -> 8.068209e-6|37.4707%|1.752453e-5 -> 1.399673e-5|20.1306%|
| p high-gate Id |1.841695e-5 -> 4.312746e-6|76.5827%|2.839304e-5 -> 7.285515e-6|74.3405%|
| n Cgg |1.909532e-6 ->1.918003e-6|**-0.4436%**|3.117631e-6 ->3.137693e-6|**-0.6435%**|
| p Cgg |2.322426e-6 ->2.316929e-6|0.2367%|4.273892e-6 ->4.262546e-6|0.2655%|

Pooled slope RMSE1.228230e-4 ->1.764839e-5, max absolute error8.460353e-4 ->1.120189e-4; pointwise improved/tied/worse105/1/38 of144. Contrast RMSE1.594545e-4 ->2.493238e-5, max8.768937e-4 ->1.111813e-4, pointwise102/0/42. Both baseline and offset maxima are below the pre-existing 0.01 decade/SD material gap used for observed robust rank/contrast checks; this is a magnitude diagnostic, not a proof that small errors cannot change ranks. Secondary full-eight slope MAE1.293512e-4 ->1.332964e-5 (89.6950% reduction), but does not replace primary six-factor failed gate. The two n Cgg group absolute MAE increases are8.4715e-9 and2.0062e-8. No weakening threshold or replacing the primary endpoint as post-hoc repair.

## Direction/rank fidelity
Both exactly recover every descriptive top (24/24), all six-factor rank orders (mean Kendall tau-b~1), all observed robust winners (20/20), all 144 slope signs (108/108 |observed slope|>=.01) and 144 stratum-contrast signs. No missed, contradictory, or additional robust winner; no observed or predicted robust switch. Both recover all 8/8 observed material working-gated contrast directions and gates, zero additional material gates; lack of additional gate is not evidence of no true nonmaterial effect. All three bilateral material edges retained:
- Low-gate Lg high-minus-low Vth thick: actual n/p -.1482707/-.1394597, B -.1478598/-.1390163, offset -.1482946/-.1394641.
- Low-gate Lg high-minus-low Vth thin: actual n/p -.1574229/-.1719885, B -.1565460/-.1713064, offset -.1575340/-.1720552.
- Low-gate logN high-minus-low Vth thick: actual n/p +.03481380/+.04159815, B +.03480564/+.04128026, offset +.03485199/+.04159249.
n-only thin logN and p-only high-V thin-minus-thick Lg recovered as well. Max absolute relative contrast magnitude discrepancy across the observed 8: B .7642%, offset .1287%; n thick logN error increases from .02345% to .10970%, despite both same-sign/gate.

## Prelocked decision
Pass pooled slope and contrast MAE strict reductions, no loss of observed robust winner, material direction, material gate recovery. Fail both all-six-pol×endpoint group nonincrease rules (n Cgg). Overall screen false. The baseline was already highly faithful on these selected associations; no additional ranking, material contrast, or action unlocked by offset. Improvement is predominantly quantitative current-coefficient accuracy, not wholly uniform, and paired repeated analysis on reused supplied labels does not constitute independent evidence. All model-derived HC3 gates are descriptive repeats of a working independent-row calculation; correlated cross-fit predictions invalidate any claim of new confidence-calibrated physical certificates. No model/candidate/guard alteration, no actual physical treatment/regret claim, no new experiment or further optimization. Preserve negative evidence in the scope of reused nominal data.

Private artifacts: LOCK.md, fidelity.py, aggregate.json (full per-factor summaries, no per-row values), compact.json, run.log.
