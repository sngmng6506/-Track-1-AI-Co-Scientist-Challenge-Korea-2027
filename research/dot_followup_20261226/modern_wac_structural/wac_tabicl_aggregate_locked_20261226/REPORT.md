# Three-total TabICLv2 foundation-model pilot — no expansion

**Decision: HOLD/STOP.** Structured total targets improve fixed TabICLv2 relative to its seven-head pilot, reducing endpoint and CP errors and head count; however, they remain substantially worse than restricted and strong endpoint comparators, and the 18-of-18 expansion gate is not met. No additional presets, no candidate selection/adoption.

## Verified setup
Official locally installed tabicl2.2.1 (BSD-3 public generic pretrained model), torch 2.10 CPU, checkpoint tabicl-regressor-v2-20260212.ckpt, immutable revision 4dcd344ece2c00be9e831fdd35bed57b5ad83e19, public provenance SHA256 0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a. Same actual local checkpoint and fixed prior seven-head pilot preset; no online download/upload/network use at inference, no nominal fitting or simulated learner labels. Two reused held WAC development panels n_low,p_high only (per cell 640 actual WAC TRAIN contexts, 160 held observations). Same fixed nominal carrier/core/input features, depth-zero subtraction, common triplet log corrections restore frozen nominal shares. Three actual total residual contexts vs seven separate component residual contexts; Cint predictions/metrics exact match prior seven-head result, an especially useful fingerprint. Algebraic aggregate/share/depth-zero closures pass; not a guarantee about physical decomposition or true WAC depth response. Input/source unchanged; restricted metric parity 0, direct RBF metric max difference 2.98e-14. Six scalar heads, CPU2, 19.37 seconds head/fit cumulative, peak RSS 760.35 MiB. Official checkpoint already locally verified; no further external data used. Recheck final organizer rules before any possible deployment.

## Pilot2 equal-cell means
| Model | Ion MARE (%) | Ioff abs-log MAE | 18 noharm |
|---|---:|---:|---:|
| restricted | .208364 | .000270720 | reference |
| direct RBF endpoints | .072538 | .004266614 | reference |
| seven-head TabICLv2 | .733172 | .000287418 | 6/18 |
| three-total TabICLv2 | .442883 | .000278559 | 11/18 |
| 3-total TabM earlier | .099488 | .000266332 | 17/18 |
| 3-total TabM extended | .091373 | .000265035 | 17/18 |

Compared to seven-head TabICLv2 (same official preset and random seed): Ion −39.59%, Ioff −3.08%, Rs MARE −35.15%, Cside −18.27%, Ieff CP proxy −12.30%, self-polarity delay CP proxy −11.12%, Cint exactly unchanged. This isolated structure/target/head count contrast supports the empirical terminal-total representation insight, but remains a two-cell repeated-data pilot, not independent evidence. Versus restricted Ion +112.55%, Ioff +2.90%; versus direct RBF Ion +510.55%, Ioff −93.47%. n_low 3/9, p_high 8/9, both fail direct RBF Ion. Expansion gate fails; six remaining folds not run.

Prior classical cubic/RBF total+endpoint CP projection in wac_aggregate_projection used an altered WAC-only carrier plus separate endpoint inversion and train means, not this frozen intrinsic/nominal logic. For context only on n_lowDepth and p_highDepth it obtained roughly .083936% Ion and .00630320 Ioff log error with cubic/RBF totals and cubic endpoint head, or .072538% Ion and .00426661 Ioff with direct RBF endpoints. These are prior observations, not new matched controlled baselines; current matched restricted and direct endpoint gates remain unchanged.

CP-derived Ieff and delay proxies refer to noisy extracted CP labels, not measured circuit response. No actual FO3/depth optimum, physical safety, official score or model-family superiority is established. Results, lock and code saved; no raw data, predictions, weights or private paths/hashes to publish. 
