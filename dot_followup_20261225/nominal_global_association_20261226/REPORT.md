# Global nominal design-factor associations — observed data only

**Useful direct descriptive evidence for preliminary/final interpretation, not a new optimized design or official seven-knob FO3 result.** No source simulator, model fit, official test/MC labels or hidden scorer used. The 1,200 n/1,200 p observed nominal rows are provided physics-simulator outputs, not real measured device results. This discrete set of observed designs and its sampling ranges define every result below. Distinct from prior secant, surrogate-local iso-leak, MC SD reliability, and WAC proxy analyses. Scoped duplicate search: latest public main recursive tree (901 paths; no matching nominal global association source), current four research ledgers and local reports/code keyword scan; direct 8-input ×4-endpoint rank association not found. No claim no other archive exists.

## Pre-output inspection/lock
Unique 8-D geometry designs=1,200 per polarity; each variable has 1,200 distinct values except rounded logN 1,191. Largest absolute pairwise input Spearman correlations n=.05046 (Tsp,Vth0), p=.07700 (Tsp,logN). This does not establish random assignment, independence or absence of higher-order confounding. The starter README states simulated data source and permitted input bounds; no explicit iid selection design. Primary all 1,200 rows; fixed contact length ≥10nm subset n=1,184/p=1,179 is a secondary point-rank comparison, not a reweighted target. W is an actual structural input and an official Task2 knob; Vth0 is retuned in Task2 rather than one of the seven perturbation steps. See the correction below.

## Largest descriptive monotonic associations
Signed Spearman rho with average tie ranks, ranking by absolute magnitude. Formally only marginal, distribution-dependent association between supplied input and one directly supplied endpoint. Off: log current at Vg=0,Vd=.65. Ion: exact supplied Id Vg=.65,Vd=.65. Capacitance: Cgg at Vg=.65,Vd=0. Vtsat: supplied field. p-type values are provided magnitudes; signs below are input–magnitude correlations, not signed-electron/hole current.

|Endpoint|n strongest (rho, resample 2.5–97.5%)|p strongest (rho, resample 2.5–97.5%)|n/p runner-up (rho)|
|--|--|--|--|
|log Ioff|Vth0 −.8659 [−.8780,−.8518]|Vth0 −.8665 [−.8784,−.8531]|Lg −.3779 / −.3887|
|Ion|Vth0 −.7111 [−.7380,−.6828]|Vth0 −.7091 [−.7362,−.6811]|W +.5188 / +.4898|
|Cgg|W +.8101 [+.7884,+.8291]|W +.8134 [+.7956,+.8306]|Lg +.3701 / +.3914|
|Vtsat|Vth0 +.9132 [+.9038,+.9205]|Vth0 +.9130 [+.9043,+.9206]|Lg +.3125 / +.3235|

All eight polarity×endpoint top ranks unchanged in all 1,024 locked row-bootstrap resamples per polarity; same top winner in contact-legal subset and 10 equal-frequency-bin adjusted eta² (kept negative when produced, score not a sensitivity decomposition). All eight pass prelocked descriptive top-driver gate (|rho|≥.15, top1 frequency≥.9, stable sign in empirical interval). Bootstrap percentiles measure sensitivity to resampling the particular observed rows, **not** confidence coverage under unknown design or source-simulator population. No selected-number-of-repeats retuning. Full input/output rank orders, signed rho and resample frequencies for all 8 features are archived in aggregate.json.

### Prespecified diagnostic excluding W (not the official seven)
Vth0 remains dominant for Ioff, Ion and Vtsat in every resample. Lg becomes dominant Cgg knob, with top frequency n1022/1024 (99.80%), p1012/1024 (98.83%). This restricted list uses the observed joint training distribution (W varied in rows), **not** W=20 held fixed, official discrete signed knob changes at the reference, or measured FO3 same-leak condition. Do not substitute these for Task2 submission values.

### Correction and official-knob input subset (post-result point ranks only)
Original LOCK incorrectly described W as not one of the seven official Task2 knobs. Preserved that LOCK, code and aggregate for reproducibility (including the historical `knob7_...` field names, which actually exclude W only). Official `spec.json knob_steps` includes Lg,Tsh,Tis,Tsp,ksp,logN,**W**, excludes Vth0 because it is retuned to maintain aggregate reference leakage. The prelocked excluding-W statistic is only a seven-input descriptive width exclusion, not the official seven. Below, derive the proper seven-input **point** orders simply by removing Vth0 from the already calculated eight-feature marginal ranks, no new labels, fit, bootstrap rerun or threshold choice. The underlying observations still vary Vth0, so even the correct input subset is not official equal-leak FO3 ranking.

|Endpoint|n: seven input order excluding Vth0 |p: seven input order excluding Vth0|
|--|--|--|
|log Ioff|Lg, Tsh, W, logN, ksp, Tsp, Tis|Lg, Tsh, logN, W, ksp, Tis, Tsp|
|Ion|W, Tsh, Lg, Tsp, logN, ksp, Tis|W, Lg, Tsh, Tsp, logN, ksp, Tis|
|Cgg|W, Lg, Tsp, Tis, ksp, Tsh, logN|W, Lg, Tsp, ksp, Tis, Tsh, logN|
|Vtsat|Lg, Tsh, W, logN, ksp, Tsp, Tis|Lg, Tsh, logN, W, Tis, ksp, Tsp|

Top signed rho are exactly the preceding runner-up values for off, Ion and Vtsat and preceding W winner for Cgg. No top1 frequencies are claimed for the post-result subset; original full-eight and excluding-W frequencies remain locked statistics with corrected nomenclature.

### Stable versus uncertain secondary effects
Off and Vtsat: Lg second and Tsh third in both polarities; off Tsh +.3085/.2636, Vtsat Tsh −.2619/−.2156. n/p polarity comparisons consistent with expected threshold/short-channel tradeoffs as descriptive trends only.
On current: W second in every resample. Tsh vs Lg order uncertain around rank 3: n Tsh top-3 83.1%, p Lg top-3 55.2%; legal-contact subset reverses p rank 3 to Tsh. Avoid proclaiming a precise order of weaker effects. Cgg third Tsp −.2620/−.2983 has top-3 frequency only .627/.725; p ksp +.267, n Tis −.2389 are plausible alternative contributors. Binned adjusted eta² top outcome winner n/p: off .7325/.7277; on .4916/.4747; Cgg .6355/.6395; Vtsat .8169/.8118. Score is sample variation between ranks of a single input; no additive variance shares or causal estimand inferred. In particular these should not be presented as percentages of physical responsibility.

## Practical interpretation and action
- Strongest evidence is broad co-variation across actual provided nominal design labels, independent of fitted surrogate's local sensitivities. Higher Vth0 jointly associates with lower Ion and Ioff and higher Vtsat. This validates the need to account for threshold–drive tradeoff in model explanation; it does **not** imply that simply changing Vth0 improves a specific FO3 design. Official Task2 re-tunes Vth0 at constant leakage, so a globally strong Vth0 association does **not** prove highest rank under that constraint.
- W's strong positive association with capacitance and on-current illustrates load–drive tradeoff. Width alone should not be optimized from Ion without load, variation, and exact circuit constraints.
- For a final interpretation report distinguish robust descriptive drivers and uncertain second-order ordering. The current key model intervention (known input Vth0 anchor) is physically motivated by Vth0–Vtsat/ Ioff observations, not an originality/causality claim. Do not change frozen R11/R19/R4, candidates or strict guard.
- A genuinely new decision question would require controlled matched, observed perturbations or independent actual source/scorer under the contest protocol; another purely marginal ranking will not resolve official equal-leak delay. This study supports report explanation but not final score or safety.

Provenance: LOCK.md, association.py, aggregate.json, run.log, replay.log. No raw input or outcome rows and no private candidate data in aggregate.
