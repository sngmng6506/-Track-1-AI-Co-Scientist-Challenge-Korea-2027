# Three-total anchored cross-fitted classical + TabM residual stack
Pre-output lock evaluates a fixed physical target representation (log Rs from Rc/Rv/Rx, log Cint, log Cside from Cgc/Cfr/Cis) with frozen intrinsic Vt0/dibl/n/K, fixed nominal shares, and exact depth-zero closure. Two locked conventional bases (anchored Ridge α=.1, or the same with anchored RBF residual KRR λ=.01) are crossed with small official TabM Huber residual head at 0/64/128 epochs. Epoch 0 is deliberately pure classical. Neural targets are actual supplied CP log-total residuals relative to frozen nominal **minus four-fold classical out-of-fold corrections**; classic models producing a row's target exclude that row. Both inner fit (4×128) and final outer fit (4×160) independently crossfit; base refits use whole current training partition before adding the trained neural head, never validation or outer held labels. Fixed 512/128 depth-aligned/hash inner selection chooses base and epoch via predeclared observed endpoint / CP-proxy composite and then refits on 640 train. Eight old 160 held development views, no generated labels or external weights. All fold coverage exactly1, no overlapping fit/held IDs, immutable inputs checked.

## Observed endpoints across all 8 held views
| Architecture | Ion MARE (%) | Ioff log MAE |
|---|---:|---:|
| Original restricted seven-CP Ridge | 0.215708 | 0.000261980 |
| Fixed/selected three-total classical Ridge | 0.102774 | 0.000262216 |
| Chosen crossfit stack | 0.094231 | 0.000262422 |
| Prior extended direct three-total TabM | 0.088753 | 0.000261361 |
| Strong direct endpoint RBF | 0.061162 | 0.003754052 |

Relative to its exact chosen conventional base, the nested stack changes Ion MARE -8.31% and Ioff log MAE +0.079%. Relative to earlier direct aggregate TabM, Ion +6.17% and Ioff +0.41% (descriptive prior experiment, not paired causal test).

| Panel family | Chosen classical Ion MARE (%) | Crossfit stack Ion MARE (%) |
|---|---:|---:|
| depth4 | 0.126523 | 0.119500 |
| hash4 | 0.079026 | 0.068963 |

## All locked inner candidates
| Base | Neural epoch | Mean inner score (lower better) | Selection count |
|---|---:|---:|---:|
| Ridge | 0 | 0.757827 | 1 |
| Ridge | 64 | 0.758202 | 6 |
| Ridge | 128 | 0.770295 | 1 |
| Ridge + RBF | 0 | 0.794106 | 0 |
| Ridge + RBF | 64 | 0.809727 | 0 |
| Ridge + RBF | 128 | 0.831626 | 0 |

All eight chose Ridge as base; 6 chose residual epoch64, one epoch128, one epoch0. The mean inner score of pure Ridge is already marginally better than a fixed 64-epoch stack, while 128 is worse; panel-specific choices explain seven neural selections. The inner comparison offers no reason to simply extend training blindly. Per-fold crossfit receipt, per-panel inner metrics, outer base/stack metrics and physical checks are retained in aggregate.

## Gate and interpretation
Overall FAIL: 65/72 original no-harm checks, 2/4 pooled mandatory endpoint gates. Chosen-classical cell no-harm 53/56. The positive Ion improvement is modest and Ioff not better; direct aggregate TabM remains superior pooled endpoints in previous exploratory run. Exactly zero parity discrepancies vs historical restricted and direct RBF controls **and** fixed three-total Ridge. No adoption or additional hybrid tuning requested from these results. Each OOF classical fit uses only three quarters of the current training partition whereas deployed base uses the full partition; thus residual targets may differ in distribution from final base errors. That limitation is inherent here and may explain imperfect benefit; no assertion that OOF stacking removes all bias. Multiple overlapping reused TRAIN splits, previous development results known, no fresh test; actual held Ion/Ioff are supplied simulation endpoints, not independent complementary circuit delay/safety/leaderboard scores. CP-derived Ieff/delay are proxies. No physical guarantee, design or depth selection, private raw labels, candidate coordinates or trained weights published.
All eight panels completed. Approximate logged neural fitting 25.2s, plus crossfits/classical fits and evaluation; not runtime superiority. Safe source/report/aggregate only. The private partial checkpoint contains input/source bindings and must not be published.
