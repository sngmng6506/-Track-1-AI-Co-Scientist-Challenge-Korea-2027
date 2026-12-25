# Fixed 16 risk-first shortlist: actual supplied nonlinear FO3 helper, still model-only
Prelock repeated nonlinear model evaluation on the previously frozen 16 candidates, no search or candidate change. Two unchanged full-training B_RBF and offset carriers, four previously fixed reference tapes (271230–271233) with 2,000 draws in each call. All 128 candidate calls and 8 reference calls valid, repeated reference quantiles/counts/geometry diagnostic exact parity (max abs difference 0). Four distinct seed tapes, identical random inputs per seed across all cells/model, shared n/p geometry and independent work-function variations as specified. No clipping. 256,000 modeled candidate draw memberships, not mutually independent draws across cells or real silicon/TCAD/official scorer. All original 16 satisfy class A input support and 12 class B.

| Model | Candidate empirical raw p99 leakage ≤3nA (all 4 seeds) | Empirical stress fraction ≤.001090908 by seed | All4 faster than paired model reference | Best worst-seed relative improvement in class A |
|---|---:|---|---:|---:|
| B_RBF | 16/16 | 8,0,16,16 | 9/16 | 4.010% |
| offset_RBF | 16/16 | 9,0,16,16 | 9/16 | 4.038% |

The raw p99 range B_RBF .716–1.117 nA, offset .716–1.121 nA. Mean empirical raw exceedance fraction .0125% each, mean empirical stressed-cap exceedance fraction .0961/.0977%. The stricter modeled *conditional QMC probability* gate previously passed 16/16 in two models/two scrambles; the empirical indicator at stress cap can fail noisy finite-tape comparison (0/16 all four seeds in both models). It is not a confidence proof or a contradiction with the numerical integration: 2,000 iid draws permit at most two exceedances for .001090908. For illustration under iid draws at a true model probability .0007, P(K≤2)=.83355 for one 2,000-draw tape and .48275 across four independent tapes; at .001090908 these are .62757 and .15511. Not a confidence test or candidate-specific probability. The candidates share random input tapes across cells, so seed-specific failures are correlated. Original conditional QMC gate stays unchanged and the empirical stress count is an additional stability diagnostic, not a new relaxation or substitute.

| Joint all models / all4 seeds | Class A (16) | Class B (12) |
|---|---:|---:|
| Raw p99 leakage pass | 16/16 | 12/12 |
| Both model empirical stress pass | 0/16 | 0/12 |
| Raw and original numerical speed guard 6.60/6.85ps | 0 | 0 |
| Every tape faster than own-model paired reference | 9 | 6 |
| Best worst-case p99 helper delay (ps) | 7.5688 | 7.5688 |
| Best worst-case relative delay improvement | 4.010% | 4.010% |

Reference model p99 means ~7.832/7.836ps and empirical leak p99 ≈2.825/2.830nA; actual hidden reference speed and fixed hidden scorer tape unknown. This is the real supplied nonlinear formula applied to learned compact-device predictions, **not** independent actual circuit evaluation. The old 13-node delay proxy best 6.323% relative proxy improvement does not establish official score; the stricter multi-tape helper comparison is ~4.01% best worst-model/worst-seed in this frozen family. No candidate adopted, same strict guards, data and raw MC arrays remain private. Avoid another identical optimizer pass absent a new drive/risk mechanism or independent scorer-compatible truth.
