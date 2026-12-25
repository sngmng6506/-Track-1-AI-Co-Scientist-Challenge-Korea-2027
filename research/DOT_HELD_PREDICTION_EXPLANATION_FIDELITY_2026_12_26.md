# Does the more accurate nominal predictor preserve electrical explanations? (26 Dec 2026)

## Scope and reproducibility
Existing nominal offset_RBF reduces curve error relative B_RBF on provided synthetic TRAIN folds; the new question is whether this translates to faithful previously observed factor association and low-gate interactions. Not a new model or architecture search. Previously archived OOF results were aggregates; no row-level prediction artifact existed. Reproduce the exact historical four arms of the fixed Task1 OOF (ten 960/240 folds; geometry-only held prediction; same train-only recovery, scalers, original degree3 Ridge and fixed KRR, known threshold offset; not a new fit recipe). 2,400 distinct held polarity/design rows, labels supplied TRAIN rather than independent hidden test. Original archive 308/308 numeric floats exactly and 1154/1154 nonfloat/gates exact, previous B baseline max0. Private endpoint artifact 2400×21 exact aligned type/ID/fold and float roundtrip; never released publicly. Independent audit 14,400 embedded true endpoint values bitwise exact to allowed input rows; 22/22 fold/pooled p95 abs/optimistic leak and 22/22 3/6nA counts exact to prior archive. No old per-row archive exists, so not claiming unavailable per-row parity. New output used only for finite held-observation explanatory scoring.

Re-evaluate the previously fixed direct observed metrics without changing definitions. Same geometry, actual vs OOF predicted values, paired evaluation. Held rows are reused development data, overlapping training folds and observational associations; not direct derivative, causal intervention, true equal-leak FO3 or model calibration at official hidden points. No new candidate or guard changes.

## Global / adjusted associations
Same previous global marginal Spearman and adjusted descriptive signed seven-step method on held actual/predicted direct curve endpoints. Vtsat extracted excluded from global curve-interpretation endpoint lock; official 7 includes W and excludes compensation Vth0, which nuisance-adjusted linear association still conditions on. Prior 3 exact direct endpoints global and all adjusted group/contrast actual summary rederived exact numeric parity.

|Metric|B_RBF absolute error to observed|offset_RBF|Relative reduction|
|--|--:|--:|--:|
|Global full rho MAE|6.3504e−5|3.3748e−5|46.9%|
|Global legal rho MAE|6.4844e−5|3.6010e−5|44.5%|
|Adjusted signed-step coefficient MAE (decade)|4.1330e−5|9.8900e−6|76.1%|

Both global full/legal 6/6 full ranks/top1, 18/18 top3, 48/48 signs, 25/25 prior material stable signs, 6/6 winner gates, binned eta² top3 18/18. Both adjusted groups 24/24 rank/top1, 168/168 sign and 118/118 prior material stable signs; all old stable top3 groups retained and no old material local reversal (r=.65 still unsupported). Global full/legal n/p off-current and Ion coefficient MAEs decline (8/12 groups), Cgg exactly unchanged (4/12 ties). Adjusted19/24 groups decline; five worsen (n r.75 Cgg, n r.85 Ion, p full Cgg, p r.85 Ion/Cgg). **No qualitative rank/selection gain**; baseline already highly faithful. All differences tiny relative to actual observed signed effects. Do not claim more accurate curve predictor automatically improves every attribution.

## Regime-specific descriptive effects
Exact previous four Vth0/Tsh input strata, support/nuisance design and six ranked knobs, same direct low-/high-gate full-drain currents and Cgg. Independent QR actual archive parity max1.69e−14, all embedded true labels exact. Compare both paired OOF predictions to actual fitted descriptive effects, not model gradient.

|Quantity|B_RBF error MAE|offset_RBF|Relative reduction|
|---|---:|---:|---:|
|144 slopes (dec/global SD)|4.83883e−5|7.93502e−6|83.60%|
|144 adjacent contrasts|7.18813e−5|1.34203e−5|81.33%|

Both preserve exact 24/24 descriptive top, 20/20 robust winners, 144/144 slope and 144/144 contrast signs, 8/8 observed material same-sign gates and no additional material gate/rank switch. Low-gate and high-gate slope/contrast errors predominantly improve. But n Cgg tiny slope MAE increase about 8.47e−9, contrast MAE increase2.006e−8; 38 slope and42 contrast points worse. Prelocked practical screen **FAIL (5/7)** owing to all-six-group nonincrease requirements. No threshold relaxation. Lg high-Vth0 low-gate association and thicker logN material contrast are preserved by both models. Numerical accuracy on current improves, no new interpretation decisions; high-Vth0 high-gate HOLD still holds.

## Coarse fixed interaction fidelity
Exact prior 5 physically motivated pair median 2×2 contrast designs, four observed endpoints, 120 planned main+interaction families. Same frozen geometry bins, observed outcome SD denominators, working t intervals/materiality as prior. Direct supplied label pairing independent verification. Actual 120 archived contrast stats max abs1.137e−12; residual contrast closure4.646e−15. Both reconstructed predictions retain all 40 D signs, all four material same-sign flags (the two bilateral low-gate interactions Lg×Vth0,Tsh×Vth0) and all 36 prior nonqualified remain nonqualified. No new qualitative discovery.

|Standardized contrast error B_RBF→offset|Outcome|
|--|--|
|120 main+interaction MAE 1.01737e−4→2.88860e−5|71.61% lower, 92/120 improve and 28 worsen|
|40 interaction MAE 1.63529e−4→4.12403e−5|74.78% lower,31 improve,9 worsen|
|4 prior material Ds|88.85% lower MAE, all4 improve|

Raw off D MAE .000338369→.000025524dec; low .000060282→.000009649; high .000019434→.000008893; Cgg4.21660e−7→4.23097e−7 fF (+0.34% worse). Four actual D absolute magnitudes about .15–.21dec, offset absolute errors single-digit 1e−6dec vs B_RBF order1e−5–1e−4. Both already extremely faithful at this finite panel. Working contrast intervals not population guarantees; no causal proof or effect transfer to independent circuit.

## What is meaningful
This closes a concrete empirical question beyond curve averages: the stronger nominal offset also improves much of the **numerical** supplied-data explanation fidelity, but baseline preserves all previous qualitative ranks, material signs and interactions, and some tiny errors increase under the predefined criteria. Therefore no independent justification to change model/candidate solely for ranking, no claim that prediction-error improvements necessarily improve every explanation, and no proof of actual same-leak FO3/physical derivative or hidden score. Keep existing R11/R19/R4 choices and strict gates. STOP same association metric sweep without a distinguishable new engineering use or actual independent data. No new solver data or stochastic run.

Primary literature: Panin's metamodel/Sobol bounds and rank reversal ([EJS DOI](https://doi.org/10.1214/20-EJS1793)); Kim et al. physics-augmented compact model derivative fidelity ([SISPAD 2020 original](https://in4.iue.tuwien.ac.at/pdfs/sispad2020/SISPAD2020_12-2.pdf)); Eom et al. [nanosheet compact prediction](https://doi.org/10.1002/aisy.202400571), different error levels for current vs derivatives. Accurate normalized prediction can constrain certain metric errors; not a generic claim that arbitrarily tiny RMSE destroys explanations. Our estimand is finite panel observation association, not derivative/Sobol/causal.

Reproduction: [fixed OOF private handoff audit](../dot_followup_20261225/task1_oof_endpoint_handoff_20261227/REPORT.md), [global/adjusted](../dot_followup_20261225/task1_oof_interpretation_audit_20261227/REPORT.md), [strata](../dot_followup_20261225/observed_strata_oof_fidelity_20261226/REPORT.md), [interaction](../dot_followup_20261225/interaction_oof_fidelity_independent_20261226/REPORT.md), [practical audit](../dot_followup_20261225/oof_fidelity_practical_audit_20261226/REPORT.md), [prior art](../dot_followup_20261225/prediction_attribution_fidelity_primary_art_20261226/REPORT.md). Dates of this experiment Dec26 KST; two directory suffixes are internal identifiers. Exact private OOF endpoints and input/manifest hashes never public; only source, lock, summary, aggregate. No candidate or official submission.
