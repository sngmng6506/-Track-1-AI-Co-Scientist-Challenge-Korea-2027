# Official TabM: matched loss and longer training, depth-aligned inner validation
Pre-output LOCK specifies architectures 3 and 7 selected in phase 1 only by inner-selection counts (four each), crossing each with per-member standardized MSE or Huber beta1 while holding initialization, minibatch/dropout seeds, architecture, optimizer, regularization, and data split identical within each pair. Checkpoints 96/192 epochs fixed; 384 budget omitted due runtime cap. Same 8 previous WAC TRAIN held panels; each 640-row outer training pool split into 512 fit /128 validation. For low/high held-depth panels validation is lowest/highest depth within outer train respectively (hash tie-break); for hash panels original deterministic hash split. Fixed ratio objective and exact comparator parity unchanged. Per-panel loss/architecture/epoch selected solely on inner validation and refitted afresh on all 640 training rows; held metrics then evaluated. Actual TabM 0.0.3, one CPU thread, no external training data/checkpoints. All 8 panels complete.

## Actual observed outer held endpoints
| Model | Ion MARE (%) | Ioff log MAE |
|---|---:|---:|
| Fixed authentic TabM | 0.400225 | 0.000270058 |
| Phase1 nested authentic TabM | 0.223692 | 0.000264123 |
| Phase2 matched/longer TabM | 0.165076 | 0.000261391 |
| Restricted ridge | 0.215708 | 0.000261980 |
| Strong direct RBF | 0.061162 | 0.003754052 |

Relative to phase1 selected TabM, phase2 Ion MARE -26.20% and Ioff log MAE -1.03%; relative to fixed prior TabM -58.75% / -3.21%. Against restricted ridge -23.47% / -0.22%; against strong direct RBF +169.90% / -93.04%.

| Held group | Phase1 TabM Ion (%) | Phase2 TabM Ion (%) | Restricted Ion (%) | Direct RBF Ion (%) |
|---|---:|---:|---:|---:|
| depth4 | 0.269770 | 0.181345 | 0.183873 | 0.075288 |
| hash4 | 0.177615 | 0.148807 | 0.247543 | 0.047036 |

## Matched loss effect on inner validation (same architecture/optimizer/init/minibatch seeds)
| Architecture | Epoch | Mean MSE score | Mean Huber score | Huber wins (8 panels) |
|---|---:|---:|---:|---:|
| 3 | 96 | 1.133927 | 1.093877 | 7/8 |
| 3 | 192 | 0.993872 | 0.965754 | 6/8 |
| 7 | 96 | 1.337964 | 1.202994 | 8/8 |
| 7 | 192 | 1.069081 | 1.034266 | 7/8 |

Lower fixed composite score is better. Huber gives lower mean inner score in all four matched architecture/checkpoint comparisons. Huber is selected in six of eight panels; MSE is selected in two. This supports a conditional robust-loss preference, not universal dominance.

## Longer training on identical fit and inner validation
| Architecture/loss | Mean 96 score | Mean 192 score | 192 wins (8 panels) | Selected count |
|---|---:|---:|---:|---:|
| 3 / mse | 1.133927 | 0.993872 | 8/8 | 2 |
| 3 / huber | 1.093877 | 0.965754 | 8/8 | 1 |
| 7 / mse | 1.337964 | 1.069081 | 8/8 | 0 |
| 7 / huber | 1.202994 | 1.034266 | 8/8 | 5 |

192 wins 32/32 matched architecture/loss/panel pairs and all 8 selected epochs are 192. This explicitly falsifies a conclusion that the previous 64/96-epoch budgets had exhausted learning potential; it does not show 384 would improve held outcomes. New depth-aligned validation and longer budgets change jointly relative to phase1, so the outer gain cannot be attributed to either alone.

## Fixed gate / evidence boundary
Overall FAIL, 52/72 per-panel no-harm checks (phase1 53/72); 2/4 pooled mandatory gates (phase1 1/4). Pooled ≥5% gain over restricted Ion and direct RBF Ioff passes; restricted Ioff and direct RBF Ion fail. Exact frozen intrinsic / zero-depth checks, finite positive currents, comparator parity max 0.0 both unchanged. No adoption, no selected design/depth, no actual circuit delay/power/score or physical safety. Observed endpoints from reused supplied WAC TRAIN, equal-weight panel means; CP-derived Ieff and delay remain proxies. The shortlist was chosen from earlier inner-validation counts across overlapping panels, so earlier inner rows can intersect a later outer holdout of a different panel. Current within-panel choice uses only current outer training data, but this sequential exploratory benchmark is not a fresh independent confirmatory assessment. Any stronger deployment claim needs a new held/evaluator protocol. It is imprudent to declare family-global inferiority or superiority based on these reused panels.
Total logged model training ~142.2 seconds, completed all eight panels under cap. Per-panel/per-cutoff metrics in aggregate.json; private source-binding checkpoint not for publication.
