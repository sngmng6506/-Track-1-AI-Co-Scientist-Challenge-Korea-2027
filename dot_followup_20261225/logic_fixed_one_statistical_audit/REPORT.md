# Fixed single speed-first candidate: postselection and next-bank statistical contract

Read only existing private per-call summary metrics, not geometry or raw samples. Using frozen ordered class speed caps from previous archive and old two-model four-seed empirical raw p99≤3nA + speed pass mask, exactly one fixed design is eligible. Its aggregate min reference-relative gain matches old audit (16.2661485%). Identity/coordinates not disclosed, no additional selection, no rerun. The old four seeds are now selection evidence **not independent confirmation**.

## Observed selected-model aggregate at old bank
Each carrier has 8000 draws (4×2000). The shares below describe the previously selected cell conditional on learned model and supplied variation, not physical process rates, postselection confidence estimates or actual score.

| Carrier | Raw cap count / fraction | Stress cap count / fraction | Scenario cap count / fraction | p99 raw leak range (nA) | p99 delay range (ps) | Paired reference-relative gain range (%) |
|---|---:|---:|---:|---:|---:|---:|
| B_RBF | 29 / .3625% | 71 / .8875% | 44 / .5500% | 2.01582–2.31600 | 6.48051–6.56930 | 16.36409–16.88772 |
| offset_RBF | 29 / .3625% | 72 / .9000% | 44 / .5500% | 2.01682–2.31991 | 6.49142–6.57898 | 16.26615–16.81712 |

Every old seed contains 5–10 raw exceedances, versus 13–21 (B_RBF) or 13–22 (offset) stress exceedances. The minimum remaining delay slack is small; empirical p99 alone gives no stored count of delay exceedances above the locked class cap. Do not conflate per-seed retrospective best relative gain with fixed-cell performance.

## Model-conditional plug-in frequency illustration
For independent iid draws within a model, K exceedances among 2000 follows Binom(2000,p). At empirical p99 with linear interpolation, K≤19 guarantees raw pass, K≥21 guarantees fail, while K=20 depends on adjacent order-statistic values. Inserting the selected old pooled rate p=.003625 gives per-seed raw pass between 99.99318% and 99.99771%; four independent same-model tapes between 99.97271% and 99.99084%. Using stress rate .008875/.009 and criterion K≤2 gives per-seed pass 3.237e−6/2.584e−6, and all-four pass 1.10e−22/4.46e−23. These are plug-in illustrations, not forecasts with quantified parameter uncertainty or evidence of actual process tail behavior; selection on old bank can make the raw estimate optimistic, and carriers share the same tapes so **do not multiply across carriers**. They highlight the order-of-magnitude conflict with the old strict stress criterion, not a permission to remove it.

## Prospective fixed-bank contract (no adoption)
1. Freeze the single eligible geometry, widths, threshold, class cap and model/checkpoint digest before reading new outcomes. Freeze a fresh, disjoint seed bank (no reuse of old candidate/reference outcomes, no model or threshold retuning, no geometry reselection, no stopping on successful seeds). 4×2000 independent helper draws per model; same bank across the two model carriers and paired reference, preserving known shared geometry variation. Any invalid/missing draw HOLD, no replacement/clipping. Optionally choose 8 tapes *before* opening any data; never extend conditionally to obtain a pass.
2. Report model-conditional per-tape empirical raw p99≤3nA and original class delay p99 cap; both all four for fixed same cell, not portfolio best. Keep original conditional QMC stress guard unchanged (already failed on old design); descriptive stress empirical ≤2 per 2000 and scenario cap2.645nA separately. Compute paired reference-relative improvement per tape and all-model/all-seed worst case; not population confidence or hidden official score.
3. For model-only statistical check, store exceedance counts at raw cap, original stress cap, and **delay above unchanged class cap**. Last count absent in old stored summaries, so cannot retrospectively certify population q99 speed. Require exact one-sided binomial upper bound U=BetaQuantile(1−alpha;k+1,N−k) (U=1 when k=N), Bonferroni alpha=.05/6 for six tests (three endpoints in each of two carriers). This avoids assuming cross-carrier independence. Count thresholds are largest k with BinomCDF(k;N,p0)≤alpha:

| Prospective draws per model | Raw or speed target p0=.01 | Stress target p0=.001090908 |
|---:|---:|---:|
| 8000 (4 tapes) | ≤58 | ≤2 |
| 16000 (8 tapes) | ≤130 | ≤7 |

These simultaneous 95% statements apply only to exceedance risks of fixed learned model + fixed supplied stochastic law; no physical uncertainty model or simulator truth is certified. The raw and stress events are nested (stress success implies raw risk bound), but the conservative six-test family is explicit and locked. Scenario count optional/descriptive; no data-dependent challenge or next bank. The stricter old conditional QMC stress gate remains unmet regardless of empirical raw-speed success, so do not adopt, submit or weaken strict guard. Report only aggregate evidence and retain earlier design untouched.
