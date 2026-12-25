# Track 1 follow-up — full-budget validation and practical circuit screening
2026-12-25 KST. Separate follow-up to R26 and the frozen R27 low-budget protocol. No alteration of R27, R11/R19 options, actual submissions, official hidden scores, released input files or original candidate archives. The user prioritizes practical contest performance over standalone mathematical novelty.

## 1. Full-budget model and decision diagnostics
All analyses used the supplied nominal simulation data (1,200 nFET + 1,200 pFET). New fixed development splits: low-W, joint short-Lg/high-Tsh, input-ID hash random, per polarity; full eligible complement training sets, not all 1,200 in a held split. Pools overlap and have been reused. The exact R11 runner and historical split/candidate archives are unavailable in this workspace.
- Controlled K/Rs perturbation: on-current compensation verified, restoring K alone with altered Rs worsened observed full I–V in 1,521/2,400 (63.375%). This is a synthetic parameter perturbation using provided observations, not causal diagnosis or actual silicon evidence.
- Raw degree-2 CP anchor vs full joint curve correction: IV error down 8.46–65.45% across four boundary cells. Joint leakage p95 increased 74.26% n and 93.35% p; n joint C–V +23.11%. Fixed gate FAIL. A separately locked extra Ioff block reduced tail error but still exceeded anchor p95 by 23.38%/27.57%, gate FAIL.
- Observed-curve recovery of seven effective CPs reduced reconstruction IV from .140015/.134563 to .00002459/.00002377 (n/p). This uses the observed curve for the same row, not new-geometry prediction. Exact-decision robustness not established by inverse fit. Matched quadratic recovered candidate failed three of four IV gates; cubic recovered vs quadratic recovered passed 20/20 gates, edge IV gains 59.56–68.00%, same held splits. Full joint correction on stronger cubic recovered anchor still failed n joint IV/CV and n/p joint Ioff p95 guards; no promotion.
- Conditional inverse-profile sufficient condition evaluated for 2,400/2,400 fixed observation profiles with directed MPFR 224-bit interval operations, exact decimal intended constants/data and fixed electrostatic recovery. Minimum on/off slope lower gap .106829/.122691 and minimum localized curvature lower bound .441702/.539569 n/p. Conditional uniqueness of the scalar profile on its given R interval, not general identifiability of all CPs, noisy measurements or future designs. This supports model verification; practical performance remains the primary target.

## 2. Finite design decisions and constraints
Same held labeled device libraries, fixed process rule and raw observed Ion/Ioff labels, 9 predeclared train leakage quantiles x 6 views. Continuum measure log-threshold between q10 and q90, uniform length, exact piecewise-constant outcome calculation up to float precision. It is NOT deployment probability nor Task4/5 circuit performance.
| model | safe-optimal /54 | false-selected /54 | continuum false-selected length % | conditional feasible regret % |
|---|---:|---:|---:|---:|
| quadratic raw |35|6|9.4756|.4728|
| quadratic recovered |33|5|10.3408|.4362|
| cubic raw |40|2|4.7255|.3365|
| cubic recovered |45|2|2.2416|.1161|
| strong full-H |46|0|.8181|.0862|
| strong diag-H |40|2|1.5464|.1267|

Full-H reduced selected-failure threshold duration by 63.5% relative to cubic recovered, but the distinct joint leakage guard still fails. The two models' own worst 5% error row-view memberships appeared on their predicted winner frontiers only 1/60 each and caused 0 of the wrong-selection length. An agreement heuristic reduced false-selected length further to .3767%, but safe-optimal length decreased (88.2535%→85.9058% with full-Ion ranking) and conditional regret increased .0862%→.1612%; its locked adoption gate FAIL. No model promotion. All aggregate calculations independently reproduced. Related prior work includes constrained decision-focused learning, epsilon-constraint fronts, and compact-parameter extraction; no standalone method novelty asserted.

## 3. Practical Task4 / Task5 follow-up
Single all-data cubic recovered-carrier predictor, nominal calculator plus deterministic finite differences; not the unavailable R11. The kit-area Pelgrom coefficient is pure inverse-area fitting from the provided groups, without subtracting geometric contribution (.001218/.001318 V·µm), hence potential conservative double count.

- Task4 fixed-shape Vth0 leakage-root screen (new explicit 1.35 stress and high-power component-log linear screen, not exact historical R17 stress): 128 Sobol shapes, 125 nominal process legal/numerically valid, 123 monotone-screen diagnostics, 38 bracketed feasible roots. Maximum same-shape delay proxy gain .948ps, but best class-A/B speed proxy 7.423/8.040ps vs 6.60/6.85ps caps; zero nominees. Gate FAIL, no Monte Carlo.
- Task5 paired fixed-area width asymmetry (area targets 2.5%,3.5%,5%; actual kit area including spacing): 32 process-legal shapes, 480 cells with 96 uniform controls and 384 paired variants, 24,000 deterministic finite-difference stencil scenarios, all valid. Reducing PD by 2nm at fixed max width and PU improved first-order WM6 in all 96 matched pairs (mean +2.87/+2.97/+3.13mV); 43/96 gained at least 3mV. It reduced read margin and increased write spread; best absolute WM6 −13.49mV, zero basic feasible/paired passes. Reducing PG instead worsened write margin. Gate FAIL, no Monte Carlo.

These are controlled proxy screens, not verified real candidate improvements. No hidden outcomes, no actual MC, no replacement of prior portfolios. Do not loosen gates after observing failures; acquire original R11 executable and historical candidate inventory for fair final comparison. Raw starter kit, private fitted parameters, selected coordinate records, and private proposal are intentionally excluded, consistent with repository policy.
