# Generic sequential certified approximation experiment

No circuit/contest records, simulation or MC. This is a test of the mathematics and decision mechanism only. One prelocked run (see LOCK.md). Train: 1,800 distinct function parameter groups × 3 segment endpoints, across exp/sin/pole-free rational/polynomial. Test: 800 new same-family groups × 3 endpoints, and 800 entirely unseen tanh groups × 3 endpoints. Three test endpoint rows within each group correlated. Exact synthetic target labels used for training and evaluation only; inference has known analytic metadata and the coefficient prefix. No family indicator or future coefficients in learner input. Metadata-withheld stress is the same tanh holdout with certificate information missing, not a new independent sample.

## What is certified

On a known analytic function f, let p_n(z) be Taylor approximation on segment [0,z]. If independent M_(n+1) bounds sup over the segment of |f^(n+1)|, Taylor's remainder theorem ensures
|f(z)-p_n(z)| <= M_(n+1)|z|^(n+1)/(n+1)! = B_n.
Return safe only if p_n+B_n<=0, unsafe only if p_n−B_n>0; abstain/advance otherwise. Enforce B_n<=.04 as additional absolute-error guarantee. The analytic bounds computed from explicit family parameters/known polynomial-envelope and tanh derivative-polynomial coefficient L1 satisfy the real-number theorem. They do not need high-order coefficient construction. All 16,200 training, 7,200 same-family held and 7,200 unseen-family numerical remainder comparisons passed with a small floating margin. This numerical check is not formal rounded interval-arithmetic verification, and it does not establish bounds for any physical model. The tanh L1 bounds [1,2,4,16,80,512] at derivative degrees0–5 are conservative; on unseen tanh the maximum observed error / B_n ratios at n=2/3/4 are .1250/.0511/.0312. Missing certificate metadata always causes hard-policy abstention.

A shared tanh MLP differentiably minimizes expected actual stop/advance/abstain risk over its sequential decisions, with hard argmax at inference and masked inadmissible stops. Unmasked MLP uses identical features/bounds and action costs, but does not mask stops. Each reached stage computes its own coefficient additions and analytic B_n; no lookahead using later coefficients. Greedy rule advances until earliest admissible certificate; fixed guarded T4 computes all coefficients and checks one bound. Count bounds and gate computations as explicit operations, rather than implying high-order bounds are free. No additional model/parameter tuning after holdout.

## Results

Each evaluated set has 2,400 rows. "Coverage" is fraction returned with a decision rather than abstention, *not* conformal coverage. Conditional false-safe denominator is number predicted safe, not all rows. Accepted MAE is not comparable across differently selective policies without accounting for coverage.

| Set / policy | Coverage % | False-safe / predicted-safe | Accepted MAE | Mean coefficients / bounds / gate calls | Weighted proxy work | Python replay ms, warm median (2400 rows) |
|---|---:|---:|---:|---|---:|---:|
| Same-family fixed T4 unchecked |100|11/1203|.017049|5/0/0|.015000|6.48|
| Same-family fixed T4 guarded |81.875|0/988|.001794|5/1/0|.018000|11.20|
| Same-family greedy certificate |81.875|0/988|.006592|3.713/1.713/0|.016278|11.88|
| Same-family unmasked learned |88.458|6/1064|.005444|3.883/1.883/1.883|.019183|72.14|
| **Same-family masked learned** |**81.875**|**0/988**|**.006335**|**3.460/1.460/1.460**|**.016217**|**68.03**|
| Unseen tanh fixed T4 unchecked |100|10/1207|.013894|5/0/0|.015000|24.69|
| Unseen tanh fixed T4 guarded |47.5|0/557|.0000916|5/1/0|.018000|30.62|
| Unseen tanh greedy certificate |47.5|0/557|.0005284|4.293/2.293/0|.019758|24.36|
| Unseen tanh unmasked learned |78.792|4/936|.002477|3.846/1.846/1.846|.018924|79.31|
| **Unseen tanh masked learned** |**47.5**|**0/557**|**.0005284**|**3.825/1.825/1.825**|**.018775**|**77.81**|

Masked route terminal counts [abstain,T2,T3,T4] = [435,1352,349,264] in same-family and [1260,741,215,184] unseen tanh. On same-family, accepted set and false-safe counts match greedy, mean coefficients and bound calls decrease, accepted mean error improves ~3.9%, but actual scalar replay is ~5.73× slower. In unseen tanh, masked and greedy have identical terminal order counts and MAE; the masked learner reduces mean coefficients (~10.9%) and bound calls (~20.4%) by terminating some hopeless abstentions earlier. The explicitly chosen weighted work proxy (.003*coefficients+.003*bounds+.001*gates) falls by ~4.97%, but actual scalar replay is ~3.19× slower. Work units are arbitrary and platform independent only as counts, not runtime improvements. Full two-policy training took .797s on one CPU thread; total main experiment 3.138s (data generation before timer). Hard policy with no bound metadata abstains on 2,400/2,400 rows, so conditional false-safe has no defined denominator; unmasked still returns all 2,400 with 9/1206 false-safe. No false-safe or false-unsafe was observed *and* the analytic stop guarantee holds by construction where valid; do not conflate this with numerical/independent physical validation.

## Counterexample and decision

A mathematically valid safety mask does not make the *neural* part necessarily useful: the same greedy certificate rule already has zero wrong decisions among accepted rows. Learning primarily avoids hopeless extra computations, yet a non-neural bound-only lookahead (future remainder bounds are analytically computable here even without high-order Taylor coefficients) might similarly identify hopeless cases, at the cost of its own bound evaluations. This alternative was not tested in this locked round. The loose tanh bound collapses coverage to 47.5% despite many accurate unchecked predictions. No learned score may replace a missing/loose proof. Guarded fixed T4 retains the same coverage and materially smaller accepted error, although it computes all coefficients; neither learned route dominates alternatives on cost, accuracy and time. **No adoption on this evidence.** Generic evidence supports a fail-closed admissible stop architecture, not that it accelerates device or circuit evaluations. For any actual hybrid physical surrogate, a valid uniform derivative/remainder bound over the entire intended segment must first exist and its derivation and evaluation cost must be audited; sampled errors or model gradients alone do not establish it.

