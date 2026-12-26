# Frozen three-total TabM on unused geometry-hash partitions
Fixed model recipe from prior eight inner selections: official TabM K8,width32,two blocks,dropout0,AdamW .002/.0003, standardized per-member Huber beta .5, batch128, 256 epochs, no selection/tuning on new held panels. Frozen nominal offset_RBF; same log-total Rs/Cint/Cside targets, nominal shares, exact depth anchor and intrinsic identity. Geometry-only SHA256 (salt and canonical little-endian float64 bytes of eight geometry columns; no depth or outcomes) defines two 160-row disjoint held folds per polarity, train on complementary640. Four predefined panels complete. Comparators fit on exact same respective640 rows: fixed matched 3-total anchored Ridge alpha=.1, original seven-CP restricted Ridge, direct strong RBF endpoint regression. Only provided WAC TRAIN extracted CP and actual observed Ion/Ioff; no external weights, generated or test labels. No held tuning.

## Actual observed new-partition held endpoints
| Model | Ion MARE (%) | Ioff log MAE |
|---|---:|---:|
| Frozen three-total TabM | 0.070096 | 0.000271407 |
| Matched 3-total Ridge | 0.074203 | 0.000271287 |
| Original restricted Ridge | 0.250808 | 0.000271780 |
| Direct RBF endpoint | 0.050010 | 0.002959520 |

TabM relative to same-target Ridge: Ion MARE -5.53% and Ioff log MAE +0.044%. Relative to direct RBF: Ion +40.16% and Ioff -90.83%.

| New held panel | TabM Ion MARE (%) | Same-target Ridge Ion MARE (%) | Overlap with each old panel (low/high/hash/hash-new, rows) |
|---|---:|---:|---|
| n_newhash0 | 0.067454 | 0.081407 | 30 / 29 / 29 / 24 |
| n_newhash1 | 0.076770 | 0.070890 | 30 / 35 / 33 / 39 |
| p_newhash0 | 0.069300 | 0.073636 | 20 / 34 / 28 / 33 |
| p_newhash1 | 0.066860 | 0.070878 | 31 / 26 / 32 / 35 |

TabM improves observed Ion on 3/4 panels vs matched Ridge; the new partitions retain a small pooled neural Ion advantage, but one n fold worsens and Ioff difference is negligible/slightly adverse. A ≥5% pooled Ion advantage alone is not strong joint evidence.

## Decision gates and limitations
Overall FAIL: original pooled mandatory 2/4 and 31/36 per-panel no-harm checks; matched same-target pooled mandatory 1/2 and 26/28. All physics/finite and train-only model checks passed; new folds do not have old numeric parity targets, but exact old recipes are invoked. Two same-polarity held folds are mutually disjoint; each intersects prior held panels in 20–39 of 160 rows. All observations were previously present in the development table, and training sets overlap. Hence this is an unused-partition check, not independent/fresh external validation; no inferential independence or confidence interval implied. No broad model-family superiority or inferiority, adoption, depth recommendation, actual design performance, circuit score, or physical guarantee. CP-derived Ieff/delay are internal proxies, not complementary device measurements. No raw rows, coordinates, weights or private bindings published.
Completed all four panels; logged fixed-model training ~10.2s. Safe code/report/aggregate only.
