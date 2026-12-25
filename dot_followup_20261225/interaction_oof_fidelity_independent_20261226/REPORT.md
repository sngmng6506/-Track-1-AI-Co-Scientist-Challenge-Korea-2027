# Independent coarse interaction OOF interpretation-fidelity audit

**No new qualitative explanation discovery; meaningful quantitative fidelity improvement.** Existing B_RBF already exactly recovered the direction and diagnostic material flags of all previously observed 40 interactions. Existing offset_RBF improves estimates' numerical fidelity, not their qualitative interpretation on these bins. No model fitting/optimization or candidate change in this scoring audit; no claim of causal isolation or actual FO3/future-design performance.

## Independent scoring contract and verification
Input-only freeze exact historical median 2×2 bins of five pairs Lg×Vth0, Tsh×Vth0, W×Tsh, ksp×Tsp, Lg×logN, both polarities, all 1200+1200 original supplied nominal observations. Four exact provided curve outcomes: off, low-gate, full-gate (both full drain; log10 A) and Cgg fF. No Ieff reconstruction. Fixed 120 contrast family, equal cell weights, use fixed observed response SD per polarity. Read primary's already-frozen exact old OOF replay CSV after receipt; exact row ID/fold and truth alignment, primary manifest SHA256, source/input hashes and archived 308/308 float values and 1154 count/gate values match. No prediction refitting by this auditor. Separate groupby/scalar summation, all prior 120 observed estimates/CI endpoints and SD reproduced to maximum 1.137e−12 absolute (including df). Paired direct contrast of prediction residuals reproduces predicted-minus-observed estimates to max absolute 4.646e−15. Initial native JSON serialization failed on numpy integer count only after computation; preserved failure and corrected serializer, no change to any contrast/method/inputs, no new model run.

## Quantitative contrast fidelity
Mean absolute predicted-minus-observed contrast error in units of the fixed observed polarity/response SD (not percentages or estimation uncertainty).

| Contrast group | B_RBF MAE (SD) | offset_RBF MAE (SD) | Relative decrease | Improves / worsens |
|---|---:|---:|---:|---:|
| All 120 | 1.01737e−4 | 2.88860e−5 | 71.61% | 92 / 28 |
| Main effects 80 | 7.08417e−5 | 2.27089e−5 | 67.94% | 61 / 19 |
| Interactions 40 | 1.63529e−4 | 4.12403e−5 | 74.78% | 31 / 9 |
| Previously material interactions 4 | 1.28887e−4 | 1.43703e−5 | 88.85% | 4 / 0 |
| Previously nonmaterial interactions 36 | 1.67378e−4 | 4.42258e−5 | 73.58% | 27 / 9 |

Interaction raw absolute error by response, 10 contrasts per outcome:
- Ioff log10(A): 3.38369e−4→2.55240e−5 dec.
- Low-gate log10(A): 6.02818e−5→9.64898e−6 dec.
- Full-gate log10(A): 1.94340e−5→8.89311e−6 dec.
- Cgg fF: 4.21660e−7→4.23097e−7 fF (**slight worsening**, ~0.34% relative; not a gain).

Four prior material observed low-gate interactions D and prediction-minus-observation errors (decades):

| Pair/polarity | Observed D | B_RBF signed error | offset_RBF signed error |
|---|---:|---:|---:|
| Lg×Vth0 n | −.211510986 | −3.5782e−5 | −7.6621e−6 |
| Lg×Vth0 p | −.146319986 | −3.3923e−5 | +5.5007e−6 |
| Tsh×Vth0 n | +.170898805 | −8.9055e−5 | −3.5667e−6 |
| Tsh×Vth0 p | +.151889872 | +4.8833e−5 | +6.3374e−6 |

All 4/4 observed material signs and flags retained by both models, same bilateral pairs. Both models 40/40 observed interaction signs, zero model-only additional material flags among 36 prior nonmaterial observations. We applied the same prespecified Welch/Bonferroni pattern calculation descriptively to model predicted values, not as a confidence interval for model effects because OOF predictions share fitted training folds and observation design is fixed. Prior nonmaterial ≠ true interaction zero, so zero new flags is not a statistical false-positive rate. Both models' contrast errors are already tiny relative to the actual observed coarse contrasts, hence no evidence of a new physically meaningful mechanism, qualitative root-cause correction or improved importance rank. Results only strengthen quantitative reproduction of existing observed low-gate interactions in the provided nominal dataset. R5/R11/R19/R4, existing guard and actual-evaluator requirement unchanged. Source, lock and aggregate only eligible for public record; never publish primary per-device OOF array/IDs or exact input cutoffs.
