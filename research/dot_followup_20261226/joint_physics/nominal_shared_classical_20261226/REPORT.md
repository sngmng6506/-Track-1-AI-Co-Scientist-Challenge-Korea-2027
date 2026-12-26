# Actual nominal TRAIN: matched classical n/p shared vs separate latent model
All 2,400 supplied n/p nominal device rows held once under the exact prior SHA256 rank modulo5 grouping; paired folds 960+960 fit /240+240 held. No cross-polarity identical geometry overlaps, no held labels used in recovery/scaling/fit. Original public Git blob exact source restored and original separate offset_RBF reconstructed without unnecessary overwritten Ioff-inversion Vt0 head. Pooled original public fingerprint parity exactly0.0 (metrics, compatibility, threshold counts). This reproduces original recipe, not a model checkpoint byte recovery.
Matched arms use identical pooled training-only geometry+polynomial scalers, same per-polarity standardized seven physical targets (linear input Vth0 residual, six log CP plus physical offsets), same independent polarity intercept, Ridge alpha .1 and scalar offset Gaussian KRR lambda .001, common train-only median geometry lengthscale. At rho0, within-task covariance unchanged, cross-task zero. Fixed rho.5 shares half task-feature and kernel covariance with other polarity, retains adapters. Both use exactly the same combined 1920 observations; cross-task sharing is the sole matched-arm change. Physical forward uses supplied compact helper, polarity train shares, no curve-generated labels; all measured endpoints supplied nominal TRAIN.

## Pooled actual observed curve errors
| Model | IdVg log MAE | IdVd MARE (%) | Cgg MARE (%) | p95 Ioff log err |
|---|---:|---:|---:|---:|
| original_separate | 0.000175704 | 0.0287573 | 0.0072354 | 0.000927530 |
| matched_separate | 0.000175726 | 0.0287546 | 0.0072335 | 0.000930270 |
| joint_shared | 0.000158774 | 0.0272269 | 0.0061267 | 0.000789084 |

Relative error changes joint vs control:
- original_separate: -9.64% / -5.32% / -15.32% / -14.93% (IdVg / IdVd / Cgg / p95 Ioff).
- matched_separate: -9.65% / -5.31% / -15.30% / -15.18% (IdVg / IdVd / Cgg / p95 Ioff).

| Polarity | IdVg gain vs matched | IdVd gain | Cgg gain | p95 Ioff gain |
|---|---:|---:|---:|---:|
| n1200 | 9.23% | 5.44% | 15.31% | 8.65% |
| p1200 | 10.08% | 5.18% | 15.29% | 16.12% |

Joint improves each of all four endpoints in every one of the ten cells versus matched separate (10/10 each). Material gate PASS: 80/80 matched and 80/80 original individual checks, all pooled 4/4 >=5% vs both. Zero false-safe at nominal individual 3/6 nA cuts, no compatibility failure/invalid outputs, p95 leakage optimism lower. Original exact pooled parity; matched pooled scaling alone negligible metric changes. Illustrative local linear score is not official and not a target of joint optimization.

## Scope and decision
Meaningful nominal shared-learning benefit under this fixed matched same-data protocol. Both polarities and all folds improve; this is stronger than a model-only anecdote. No learning-dependent selection of rho, no adoption or claim about true circuit safety/official test; old reused TRAIN development folds not freshly independent. Cross-polarity sharing does not establish a physical causal mechanism. Next test unchanged rho.5 on predefined boundary stress views and decision-facing transfers, not a new hyperparameter search. Safe aggregate, code and lock only; no private row-level predictions, geometry, labels, weights or binding receipt public.
