# Observed electrical influence: global ranking, operating regime interaction and decision limits (26 Dec 2026)

## Why this round is useful
The organizer's [designated problem PDF](https://drive.google.com/file/d/1Xo0UtSoG9P6p_emc2-b4cDJDExCu4ByN/view?usp=sharing) printed pp.4–5, independently viewed from the [official notice](https://aifactory.space/ko/competitions/9332/posts/notice/271), requires interpretation of structure/electrical effects and parasitic R/C by knob, staged reuse of the previous predictor, variability and write-tail handling, WAC gain conditions, and AI prediction-error management; extra self-generated simulation data is prohibited. The supplied helper/MC is the intended downstream model-analysis route, not an independent answer simulator. We now use *provided observed synthetic nominal labels* (1,200 unique designs per polarity), not fitted surrogate outputs, extra simulation labels, candidate search, new test labels or actual measurements. The practical question is whether a broad importance statement obscures the near-threshold drive/capacitance tradeoff found in H4a–H4d.

## 1. Broad observed nominal associations
Pre-output lock: eight geometry inputs, four exact response endpoints: log Ioff at Vg=0,Vd=.65, Ion at Vg=Vd=.65, Cgg Vg=.65,Vd=0, supplied Vtsat. Ties-aware signed Spearman, 1,024 fixed row-bootstrap repeats per polarity, point sensitivity to legal-contact subset and adjusted 10-bin between-group score. All n/p 1,200, 1,184/1,179 legal-contact. Pairwise input maximum |rho| .0505/.0770; does not establish independent sampling. Main rankings:

|Endpoint|n strongest (rho)|p strongest (rho)|runner up n/p|
|---|---:|---:|---|
|log Ioff|Vth0 −.8659|Vth0 −.8665|Lg −.3779/−.3887|
|Ion|Vth0 −.7111|Vth0 −.7091|W +.5188/+.4898|
|Cgg(.65)|W +.8101|W +.8134|Lg +.3701/+.3914|
|Vtsat|Vth0 +.9132|Vth0 +.9130|Lg +.3125/+.3235|

All eight winners retained in all 1,024 resamples, legal subset and secondary binned ranking. Resample frequencies are sensitivity to provided rows, not population coverage guarantees. Earlier lock mislabeled excluding-W subset as official seven; correctly the seven Task2 knobs include W and exclude shared leakage-compensating Vth0. Prior lock preserved with explicit correction. Simply remove Vth0 from existing point ranks: Lg leads off/Vtsat, W leads Ion/Cgg both polarities. No new bootstrap claim for that post-report subset. These are marginal raw design distribution associations, *not* equal-leak FO3 causal rankings.

## 2. Direct adjusted signed-step associations: broad versus supported relative reference neighborhoods
Independent prelock: all eight inputs included as descriptive OLS covariates, Vth0 nuisance, seven official signed step effect sizes standardized by broad legal response SD; four direct log electrical endpoints. Fixed relative normalized reference L2 radii .65/.75/.85. Counts .65 n48/p41 (abstain min80), .75 107/109, .85 220/220; all usable groups + five fixed delete-fold checks satisfy stated support/rank/conditioning rules.

|Broad adjusted top-three effects (reported in response SD units)|n|p|
|---|---|---|
|off|Lg −.334; Tsh +.255; logN +.078|Lg −.337; Tsh +.258; logN +.077|
|on|W +.418; Tsh +.292; Lg −.287|W +.428; Tsh +.299; Lg −.294|
|low-gate full-drain|Lg −.289; Tsh +.239; W +.136|Lg −.281; Tsh +.252; W +.130|
|Cgg|W +.694; ksp −.317; Lg +.316|W +.681; Lg +.311; ksp −.309|

ksp signed official decrease, not increased permittivity. All 16 broad-local comparisons share top-three set; rank Spearman .893–1; 13/16 both groups stable top-three under every deletion. **0/16** prelocked material stable sign reversal or 2× effect magnitude shift, but closest .65 unsupported; this is not an isolated local derivative or proof of additivity. Previous n raw unretuned Ioff/Cgg diagnostic magnitude comparisons (not retuned FO3) top-three agree 12/12, rho .964–1, Ioff signs 5–7/7 and Cgg 7/7. No model promotion.

## 3. Regime-dependent low-gate association in directly observed data
Exact provided I(.325,.65), I(.65,.65), Cgg(.65), log transformed. Fixed bins Vth0≥.45 and Tsh≤5.5nm. Cell sizes n711/239/189/61, p708/250/179/63 (lowerV thick/thin, highV thick/thin), all eight cells and 16 fixed hash halves support/rank pass. Adjust eight globally standardized inputs; primary rank excludes two stratifiers, six remaining. Approximate simultaneous HC3 intervals and rank stability/material margin fixed beforehand, not formal causal inference. Lg low-gate and W Cgg top all 8/8 by locked rule. W descriptive high-gate winner all 8, interval separation only 4 lower-Vth0 cells; higher four HOLD. **No robust dominant switch across strata**. However absolute Lg low-gate slope grows **2.28–2.49×** with high Vth0 across both thickness strata/polarities. High−low Vth0 difference in Lg low-gate slope n/p −.1483/−.1395 dec per global input SD (thick), −.1574/−.1720 (thin), and logN thick +.0348/+.0416. Three bilateral same-direction material contrasts; additional one-sided contrasts not replicated. Independent QR review reproduces all 192 coefficients to max 3.86e−15 and HC3 SE to 1.25e−15. This strengthens metric-specific bottleneck explanation, not causal effect of changing process.

## 4. Independent observed-bin interaction check
Five predeclared physical pairs (Lg×Vth0, Tsh×Vth0, W×Tsh, ksp×Tsp, Lg×logN) × 4 outputs × 2 polarities, each pair split at polarity-specific median, min100/cell; all 10 panels supported, min290. Additivity D=m11−m10−m01+m00, equal-cell weighting, 120 planned main and interaction contrast family, Welch conditional t+Bonferroni intervals and material gates ≥.10 response SD and ≥25% dominant main fixed. Four of 40 interaction contrasts qualified (six nominal interval nonzero, four corrected), all low-gate current. Two replicated pairs:

|Pair/polarity|D in log10 current|Model-based Bonferroni 95% interval|D/dominant abs main|10^D ratio-of-ratios|
|--|--:|--|--:|--:|
|Lg×Vth0 n|−.2115|[−.3161,−.1069]|36.4%|.6145|
|Lg×Vth0 p|−.1463|[−.2527,−.0399]|26.6%|.7140|
|Tsh×Vth0 n|+.1709|[+.0621,+.2797]|29.9%|1.4822|
|Tsh×Vth0 p|+.1519|[+.0444,+.2594]|27.4%|1.4187|

D is the high-minus-low Vth0 log response contrast in the high geometry bin minus the corresponding low bin; ratios of group geometric mean current ratios, **not per-device improvement nor independent physical intervention**. The other 36 not qualified; two nominal-only results explicitly rejected on adjustment. Max nuisance balance span .2478 SD near .25 warning, not matched or causal. Intervals are repeated-sampling diagnostics conditional on model assumptions, not guaranteed actual population CI. Independently reproduced 120 contrast/SE/CI fields to max 3.55e−15. The median-bin and strata slope scales differ; only directional corroboration. Existing OOF aggregate files lack row-level predictions, so observed-versus-OOF attribution rank agreement not assessed (no new refit).

## 5. Practical decision, negative results and next action
The **explanation corroboration** gate passes; there is no robust evidence of broad/local rank switch, but strong replicated operating-regime association magnitude shift. This concretely supports the documented near-threshold bottleneck: low-gate Lg/Tsh behavior depends on Vth0, whereas width also raises capacitance and high-gate rank uncertainty increases in high-Vth0 groups. Different objectives require different rankings. Vth0 is retuned, not freely ranked in Task2. Actual same-leak FO3, combined leakage/drive/load superiority, stochastic p99/6σ, WAC depth regret not proven. Earlier fixed candidate retains raw-model potential but strict guard and actual evaluation remain unmet; no model/candidate replacement or guard change, no repeat proxy optimization.

Future independent check, if legally available: existing fixed INV and its unchanged reference, each n/p role at exact off (0,.65), low-gate (.325,.65), high-gate half-drain (.65,.325) =12 current values, direct C_L and FO3 plus R component measurements if available. Actual supplied high-gate grid is full drain, **not** the high-gate half-drain component of Ieff. Cgg is not total circuit load. This compares drive/load discrepancies for fixed designs; validating causal interactions would require matched factorial independent observations. No new simulator labels generated. Official staged predictor reuse is a separate implementation contract: optional later checkpoint-only Task2 diagnostic from same frozen model can improve provenance, not change numerical HOLD or prove improvement.

## 6. Prior-art position
Ha et al. IEEE Access 2023 ([DOI](https://doi.org/10.1109/ACCESS.2023.3330773)) includes ML features geometry/workfunction and electrical figure-of-merit feature importance; Butola et al. ([DOI](https://doi.org/10.1109/ACCESS.2022.3188690)) uses ANN plus permutation importance for nanosheet variability; Yoon et al. ([DOI](https://doi.org/10.1109/JEDS.2018.2866026)) treats width-drive/load tradeoff; Hosoda/Hiroki ([DOI](https://doi.org/10.1002/ecj.12480)) studies bias-dependent thickness sensitivity. Observational ranks do not establish causal effects or formal Sobol sensitivity (Song et al. [DOI](https://doi.org/10.1137/15M1048070); Janzing et al. [PMLR](https://proceedings.mlr.press/v108/janzing20a.html); Apley/Zhu [DOI](https://doi.org/10.1111/rssb.12377)). Novelty is not generic sensitivity or ML optimization; defensible contribution is task-specific residual modeling and independently checked supplied-observation interpretation + real decision limitations.

## Suggested concise plan addendum (Korean)
“제공 명목 n/p 각 1,200개 분석에서 Vth0는 누설·구동·문턱전압과 가장 강한 관계를, W는 게이트 용량과 가장 강한 관계를 보였다. 높은 Vth0 조건에서 Lg의 저게이트 전류 연관성이 양극성에서 2.28–2.49배 커졌고, 별도 사전 고정 2×2 비교에서도 Lg×Vth0 및 Tsh×Vth0의 비가산성이 두 극성에서 일치했다(40개 중 보정·실용 기준 통과 4개). 동일 누설 FO3 개선을 의미하지 않으며, 저게이트 전류·고게이트 전류·기생부하를 분리해 독립 검증한다.” Native official draft remains as previously delivered until user/team fields and rendering checked.

## 7. Official requested parasitic R/C mechanism: observed reported noisy compact components

Separate pre-output lock used reported noisy CP labels Rc/Rv/Rx and Cgc/Cfr/Cis/Cint, *not* exact observed parasitic measurement. One-side Rs=Rc+Rv+Rx; one-side Cside=Cgc+Cfr+Cis; structural full-inversion budget Cint+2Cside is not direct Cgg, nor circuit C_L. Across the supplied 1,200 rows per polarity, mean row-wise Rs shares Rc/Rv/Rx n 76.40/14.12/9.48%, p 74.08/14.62/11.29%; Cside shares Cgc/Cfr/Cis n 55.33/9.01/35.66%, p 55.48/9.06/35.46%. C_budget vs exact observed Cgg(.65) rank rho .99836/.99847, observed/budget percentile ratio [.9857,1.0128] n/[.9865,1.0131] p. Raw budget is below observed in 586/579 rows: it is not a bound.

Fixed high-minus-low input quartiles (300 each per polarity, other inputs vary), contrast divided by corresponding full-sample mean total. Component contributions sum algebraically to each total, not physical causal attribution. Some signs relevant to prior nominal bottlenecks:

|Raw variable increases across quartiles|Rs n/p (%)|Dominant reported R term (pp)|Cside n/p (%)|Dominant Cside terms (pp)|Exact observed Cgg n/p (%)|
|--|--:|--|--:|--|--:|
|Tsp|+31.25/+30.67|Rc +31.49/+31.44|−25.87/−29.31|Cgc −24.31/−25.78|−10.19/−11.90|
|W|−26.46/−26.10|Rc −18.84/−19.01; Rv,Rx also decrease|+29.78/+30.81|Cgc +13.52/+14.47; Cis +14.08/+14.09|+29.70/+30.19|
|Lg|+15.79/+16.76|Rc +14.42/+15.12|+1.20/+2.07|—|+13.82/+14.71|
|ksp|+.71/+1.22|—|+25.89/+27.09|Cgc +22.67/+22.78|+9.18/+10.29|
|Tis|+5.19/+7.12|Rx +5.12/+5.81|−22.47/−24.89|Cis −22.62/−22.94|−9.14/−9.54|

Across 38 locked material contrasts (>=5%), legal contact subset changes no signs; largest shift 1.78 percentage points. These support tradeoffs (e.g. wider channel reduces raw reported resistance while increasing capacitive load; bigger spacer decreases capacitive coupling while increasing contact resistance). Do not infer matched-leak FO3 direction; high-vs-low quartiles confounded by other geometry, CPs are noisy extraction, exact Cgg is different from C_L, ksp official Task2 step is a decrease. No new model or source simulator. The bootstrap and algebraically exact component sum remain descriptive checks only.


## Reproducibility and scope
[Global ranking](../dot_followup_20261225/nominal_global_association_20261226/REPORT.md), [partial association](../dot_followup_20261225/task2_observed_partial_association_20261226/REPORT.md), [strata compact](../dot_followup_20261225/observed_strata_association_20261226/compact.json), [pair interactions](../dot_followup_20261225/observed_pair_interactions_20261226/REPORT.md), [noisy R/C](../dot_followup_20261225/nominal_parasitic_components_20261226/REPORT.md), [prior art](../dot_followup_20261225/design_factor_primary_art_20261226/REPORT.md), [practical gate](../dot_followup_20261225/data_association_practical_gate_20261226/LOCK_AND_INTEGRATION.md). Each analysis source and pre-output lock is next to its report/aggregate_public.json. Run against authorized kit in workspace layout; partial comparison requires previously generated private Task2 diagnostic exports. Public aggregates include grouped statistics and failures; provided data digest removed from interaction aggregate, no raw data, design IDs, outputs, candidate coordinates, weights or hidden labels. The field names and official-step correction in global REPORT override the historical erroneous description in LOCK; no change to original calculation. Independent code and repeat checks retained privately. No new candidate, no submission.
