# Task3 local-variation transfer of the Vt0−Vth0 residual

**Negative transfer / retain existing Task3 choice.** The nominal Task1 offset correction produces much smaller full-curve error in the fixed development views; this does not imply materially better local-variation prediction.

Use the exact previous eight polarity/group folds (160×40 supplied Vtsat/log10_Ion draws), exclude held 20 nominal IDs and matching geometries per fold (1,180 fit rows); fit model-specific AVT on 60 complementary MC groups only. Same fixed local geometry stencil and separate additive work-function shift as the prior B/B_RBF study. Strict physical and positive covariance checks pass; no sample is dropped. B and B_RBF all archived pooled/per-polarity distribution, sample-SD and AVT fingerprints reproduced with maximum absolute difference 0.

| Pooled held group metric | B | B_RBF | Vt0−Vth0 offset_RBF |
|---|---:|---:|---:|
| Vtsat SD MARE | 9.29386% | 9.28597% | 9.29819% |
| Vtsat SD RMSE | 3.04980 mV | 3.04492 mV | 3.04534 mV |
| log10_Ion SD MARE (unscored) | 9.49492% | 9.50830% | 9.50235% |
| log10_Ion SD RMSE (unscored) | .00389820 dec | .00390274 dec | .00390377 dec |
| Vtsat 90% nominal-centered model coverage | 89.969% | 89.953% | 90.047% |
| log10_Ion 90% model coverage | 89.875% | 89.797% | 89.797% |
| Vtsat central pinball | .002821015 V | .002821261 V | .002821010 V |
| log10_Ion central pinball | .003524831 dec | .003524727 dec | .003524465 dec |

Per-polarity Vtsat SD offset MARE n=9.49728%, p=9.09910%, both within prior 1% relative noninferiority gates vs B and B_RBF. Pooled 5% MARE reduction required by existing superiority gate does not occur; both pooled pinball superiority gates also fail. Vs B pass 15/18, vs B_RBF 14/18 (additional marginal pooled RMSE failure). Near-identical model-derived variability despite much stronger nominal predictive fit. Variability depends on local derivatives and complementary fitted AVT; the available 40 samples/group cannot support rare hazard certification. The nominal offset arm must not be promoted for Task3 solely because its Task1 curves improve. These are reused local TRAIN simulator observations, not real circuit output, new MC, hidden test or official scores.

Reproduction: run `python vt_offset_task3/vt_offset_task3.py` under the existing project layout with authorized supplied kit and earlier local distribution archive (regenerate `latent_kernel_local/latent_kernel_local.py` first if full archive not present). Public summary excludes model-specific fitted fold parameters; retain full local aggregate privately. No raw geometry, outputs or model weights published.
