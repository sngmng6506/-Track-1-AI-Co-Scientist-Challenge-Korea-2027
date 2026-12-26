# Task4 equal-budget constrained Pareto search vs direct Sobol (2026-12-26)

New practical optimization comparison in response to user request; model-free NSGA-II style with constraint domination and crowding, not a surrogate fit to simulated training labels. Same frozen offset_RBF, direct 9D legal nominal input + support prefilter, shared 32 initial (5 old H4k warm +27 Sobol); 96 subsequent evaluations each. Three objectives: FD p99 delay proxy, stressed conditional leakage tail, variation-box exit. Raw leakage conditional model P(>3nA)<=0.008 is a conservative search screen, not the official hidden empirical p99 criterion or actual leakage guarantee. F1/F2 are hypothetical multipliers, old strict separate. See LOCK.md.

| Development proxy metric | Sobol | Adaptive |
|---|---:|---:|
| charged calls |128|128|
| finite |128|128|
| raw-screen feasible |21|64|
| feasible nondominated |13|30|
| old strict proxy |0|0|
| selected raw/F1/F2 pass |5/5/5|5/5/5|
| best gain raw/F1/F2 |17.2160% each|17.2160% each|

Common32 initial has10 feasible; 224 actual candidate screening calls×512=114,688 model-risk memberships. 200 distinct exact inputs due to 24 shared Sobol injections evaluated as separate arm calls (56 total cross-arm common inputs), counted under both budgets. Fixed five sets overlap4; same minimum pairwise separation .782594. Adaptive generates72 accepted input proposals, no invalid arithmetic/input rejects. Input-only Sobol prefilter eligible3803/4096. Feasible point count +43 and front count +17 are exploration-efficiency evidence under one seed, not global Pareto coverage or statistically established algorithm superiority. Same objective values could come from near-related inputs. Baseline is strong warm-start direct Sobol, not the historical root-tuned optimization.

Prelocked F2 gain >=.30pp improvement fails (same gain), other gates pass. No fresh confirmation, candidate adoption or new MC. Existing rules and previous portfolios unchanged. Independent reproducible deterministic replay checks metrics/legality/locks; the repeated screen is not new evidence. User's Pareto hypothesis worth exploring for candidate diversity, but optimization complexity alone does not establish improved hidden score. STOP this exact search configuration. Audit.py produces aggregate and optional private metric table; publish only aggregate.
