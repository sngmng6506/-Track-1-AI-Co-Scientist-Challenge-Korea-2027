# WAC aggregate TabM: extended training and controlled loss comparison

**Decision: HOLD and stop extending this head.** Earlier three-total TabM result materially exceeded restricted physical baseline for Ion but no strong comparator dominance. Training longer yields only a small incremental endpoint gain, one more failed CP gate, and no change to pooled gate count. The robust-loss experiment gives a repeatable training-only preference for normalized Huber at these settings. Not evidence that neural optimization is exhausted or broadly inferior.

## Prelocked experiment and checks
Same frozen nominal carrier and shares, actual supplied WAC TRAIN labels only, log-total residual outputs (Rs/Cint/Cside), positive terminal behavior and exact depth anchor. Same reused 8 development panels; no new circuit/simulation labels, hidden labels, candidate selection, score claims, or nominal training. Inner low/high validation moved to nearest held depth edge *within outer train only* (128/640); hash inner validation unchanged. New AdamW batch128 and epochs64/128/256, 2 matched architectures each MSE vs normalized Huber beta .5; paired init and batch seeds by architecture, full inner training-only selection on unchanged score, fresh outer fit. New batch/split/seed and epoch range compared with earlier three-output audit, so before/after cannot identify training length alone. All eight completed within 240s cap with atomic source-bound receipts, exact restricted/direct historical metric parity 0, all intrinsic/aggregate/share/zero-depth/finite checks passed. All results scope limited to supplied observed WAC table; derived Ieff and delay are CP proxy not measured circuits. No deployment.

## Held equal-panel means and gates

| Model | Ion MARE (%) | Ioff absolute log MAE (decade) |
|---|---:|---:|
| restricted frozen-offset component model | .215707885 | .000261979624 |
| direct RBF endpoints | .061162330 | .003754051930 |
| earlier 3-total TabM | .091543880 | .000262184558 |
| extended matched-loss 3-total TabM | .088753437 | .000261360948 |

Extended vs earlier 3-total: Ion −3.05%, Ioff −0.314%; Rs MARE +.97%, Cside −1.33%, Cint +2.50%, modeled Ieff +.0085%, modeled self-polarity delay proxy +1.22%. Earlier 66/72 no-harm decreases to 65/72: six direct RBF Ion fails and one extra restricted Cint fail. Pooled 2/4 gains unchanged. Compared to restricted: Ion −58.85%, Ioff −.236% (insufficient ≥5% gain), Cside −37.56%; compared to direct RBF Ion +45.11%, Ioff −93.04%. Strict joint gate **FAIL**. Marginal gain <5% vs earlier, not a material improvement to justify further repeated model search.

## Matched loss experiment, inner validation only
| architecture | MSE mean best score | Huber mean best score | paired Huber wins | mean best epoch |
|---|---:|---:|---:|---:|
| small (k8 width32 blocks2, wd .0003, no dropout) | .758239 | .704200 (-7.13%) | 8/8 | 256 |
| wide (k8 width64 blocks2, wd .003, dropout .1) | .788293 | .740066 (-6.12%) | 8/8 | 256 |

All 8 outer refits selected small Huber with 256 epochs; every inner config (32 total) peaked at the epoch ceiling among the three milestones. This supports a finite matched-seed, matched-architecture inner validation loss preference, not causal held-out MSE-vs-Huber comparisons (only selected refit used outer labels) or a global conclusion about capacity/training convergence. Future independent validation would matter more than indefinite deeper optimization on the same eight development folds.
