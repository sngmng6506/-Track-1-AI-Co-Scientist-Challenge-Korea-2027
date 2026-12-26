# Official TabM: diverse capacity/loss/regularization with nested train-only selection
Predeclared LOCK: actual TabM 0.0.3 (no external pretrained weights/data), 8 configurations across width 32/64/128, K 4/8/16, 1–3 blocks, dropout 0–.10, AdamW lr .0005–.003 and wd .0001–.003, standardized per-member MSE/Huber. Each of the 8 original WAC TRAIN n/p 640/160 outer panels has a deterministic hash 512/128 training-only inner split; fixed 16/32/64/96 cutoffs, fixed Ion/Ioff/CP-proxy ratio objective plus CP deterioration penalty relative to inner restricted comparator. Per-panel best config and epoch selected solely by inner validation, then fresh full 640-row refit; all outer metrics calculated afterward. Same frozen nominal, intrinsic coordinates, and depth anchoring; all exact identities and CP-current checks pass. No held adjustments. All 8 panels completed; equal-weight means across overlapping held views, not independent test replicates.

## Actual observed outer held endpoints
| Model | Ion MARE (%) | Ioff log MAE |
|---|---:|---:|
| Prior fixed authentic TabM | 0.400225 | 0.000270058 |
| Nested-selected authentic TabM | 0.223692 | 0.000264123 |
| Restricted ridge | 0.215708 | 0.000261980 |
| Strong direct RBF | 0.061162 | 0.003754052 |

Compared with the prior fixed authentic TabM, nested selection changes Ion MARE by -44.11% and Ioff log MAE by -2.20%. Relative to restricted ridge, these are +3.70% and +0.82%. Relative to strong direct RBF the changes are +265.74% and -92.96%.

| Group | Nested TabM Ion MARE (%) | Restricted Ion MARE (%) | Direct RBF Ion MARE (%) |
|---|---:|---:|---:|
| depth4 | 0.269770 | 0.183873 | 0.075288 |
| hash4 | 0.177615 | 0.247543 | 0.047036 |

## All predeclared inner configurations
Mean score = mean of each panel-specific best inner score; lower is better. This quantity is only a selection diagnostic, not held performance per config.
| ID | K / width / blocks | Dropout | LR | WD | Loss | Max epoch | Mean best epoch | Mean best inner score | Selected |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 8 / 32 / 2 | 0.0 | 0.002 | 0.0003 | mse | 64 | 64 | 1.120104 | 0 |
| 1 | 4 / 64 / 2 | 0.1 | 0.001 | 0.001 | mse | 96 | 96 | 1.091231 | 0 |
| 2 | 8 / 64 / 2 | 0.05 | 0.001 | 0.0001 | huber | 96 | 96 | 1.016051 | 0 |
| 3 | 4 / 128 / 2 | 0.1 | 0.001 | 0.003 | huber | 96 | 96 | 0.930280 | 4 |
| 4 | 8 / 64 / 3 | 0.05 | 0.0005 | 0.0003 | mse | 96 | 96 | 1.126895 | 0 |
| 5 | 4 / 32 / 1 | 0.0 | 0.003 | 0.001 | huber | 96 | 96 | 1.060029 | 0 |
| 6 | 16 / 32 / 2 | 0.05 | 0.002 | 0.0003 | mse | 64 | 64 | 1.166740 | 0 |
| 7 | 8 / 64 / 1 | 0.0 | 0.003 | 0.0001 | huber | 96 | 96 | 0.939733 | 4 |

All 8 selections at epoch 96, Huber loss: config 3 selected four times and config 7 four times. Because every configuration's mean best epoch equals its maximum training budget, convergence has not been demonstrated. Configuration, loss, capacity, LR, regularization, and training steps changed jointly; Huber is promising under this protocol but no isolated causal loss effect is identified. The inner random splits also do not mimic low/high held-depth tails; the observed within-support hash improvement and depth-tail degradation make this limitation concrete.

## Frozen research gate and scope
FAIL: 53/72 individual no-harm gates (prior fixed 47/72) and 1/4 pooled endpoint ≥5% superiority gates; exact outer restricted and direct RBF parity maximum both 0.0. Both supplied observed Ion/Ioff endpoint gates against restricted did not pass. While diverse training materially improved the model, this specific nested selection procedure is not superior overall. One small grid does not reject the TabM family; training budget and validation-regime mismatch remain testable candidates only in a separately locked experiment. No adoption, new depth recommendation, physical guarantee, circuit performance or official score. The same previously examined held panels were reused, not fresh confirmatory data. The CP-derived Ieff/delay metrics are proxies, not real circuit observations.
All 8 panels complete; total logged inner/refit training time ≈127 CPU-seconds (one thread per run); not a speed superiority claim. Aggregate per-cutoff metrics, selection records and comparator parity are in aggregate.json; private source-binding checkpoint must remain private.
