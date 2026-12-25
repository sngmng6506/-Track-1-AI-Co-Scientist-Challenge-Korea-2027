# Cached conditional risk arithmetic: exact legacy-comparison engineering

## Decision
This is an engineering-only acceleration of the already fixed new OffsetCircuitModel conditional risk evaluator, not a new leakage model, calibration, candidate, or physical test. Preserve original finite 24-bisection shift cap ±.2 V and its upper-bound convention, and all numerical/selection thresholds. No true MC or hidden scorer. Candidate roots may still require a different CP cache at each work-function value: the model residual depends on Vth0. No reuse across changed geometry/node/work-function is permitted.

## Method
For a shape and fixed Vth0/node set, the conditioned sampled n-side current is calculated using the supplied kit ids and integrated p-side compact coordinates. Store these once per chunk and evaluate multiple leakage caps. For an active integrated pole with target y>0, internal voltage w=VDD−2yRs>0, the monotone internal overdrive equation is
$$
 t=F(t)=\rho\big[(.06+.25t)^{1.8}+w^{1.8}\big]^{1/1.8},\quad \rho=y/(Kw).
$$
If rho<4, F is Lipschitz with constant at most .25rho<1, and F(0)≤t*≤F(0)/(1−.25rho). Run five fixed updates of lower and upper brackets, invert softplus with stable expm1, then snap the approximate shift root upward to the original 24-step grid. At proposed adjacent grid boundaries verify **exact original kit id_int** sign convention: current residual >0 below and ≤0 above. Any questionable node falls back to the original 24-step bisection without selection/clipping. Endpoint branches use original sign convention and probabilities. Thus the numerical shortcut retains the finite legacy bracket rather than treating approximate inversion as an unconservative root. Limited floating arithmetic validation follows; not an exhaustive guarantee for all geometry inputs.

## Prelocked benchmark
Seven immutable shapes (old six and official reference), eight cap values (nA 1,1.5,3/1.35,2.5,2.645,3,3.5,4), original q1024/4096 node sets, no new geometry search. Execute both full original repeated model predictions, cached original bisection, and cached accelerated inversion.

| Result | q1024 | q4096 |
|---|---:|---:|
| Cached original vs repeated original max absolute probability difference | 0 | 0 |
| Accelerated vs original max absolute probability difference | 1.39e−17 | 2.78e−17 |
| Interior root nodes across fixed caps | 56,883 | 227,488 |
| Fallback nodes | 0 | 0 |
| Guard flips at .01, .001090908, .0007, .0008 | 0 | 0 |
| Cached solver speedup (two runs) | 1.39–2.09× | 1.99–2.13× |
| End-to-end 8-cap repeated-call speedup (two runs) | 5.83–7.68× | 5.53–6.59× |

Original six raw/stress count and q4096 extrema fingerprints pass. Cap monotonicity holds. Two independent replays produce exactly equal numerical aggregates once wall timings excluded. Timings measured in shared CPU setting, not deployment guarantee. The acceleration primarily comes from avoiding duplicate offset-model predictions when evaluating multiple caps, so it does not imply that a one-cap design search is ~6× faster.

Two independent synthetic arithmetic unit tests (not physical design data) pass; one exercises a wide positive CP arithmetic range and 39 fallback nodes among 2,520 interior nodes. Explicit sampled-pole saturation and impossible internal voltage branches match original. This validates error handling on test cases, not unseen circuit safety.

## Reproduction
Run with the authorized private starterkit and earlier private old-six coordinate reference archive `rare/private_points.json`; public code alone does not provide these. From project root, run:
```
python track1_private/logic_risk_engine/benchmark.py
python -m unittest discover -s track1_private/logic_risk_engine -p 'test_engine.py'
```
When the candidate search computes multi-cap check on a fixed panel, import `risks_multi(model,X,V,Z,caps,chunk=24)`, which returns caps-by-shapes; alternatively `risk(model,X,V,Z,cap)` for a single cap. For new candidate finalists, retain original locked solver parity checks. Source/lock/aggregate summaries only; do not publish original point coordinates or private model weights.
