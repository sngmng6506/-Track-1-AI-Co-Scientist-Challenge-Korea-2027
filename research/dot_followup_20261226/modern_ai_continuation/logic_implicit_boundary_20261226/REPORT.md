# Task4: conditional-tail implicit-gradient constrained continuation

**Decision: HOLD_CONFIRMATION_STOP; retain existing candidates.** A distinct local model-free optimizer achieved a material paired *modeled* speed improvement, but failed the unchanged prelocked fresh F2 and empirical stress gates. No further local rerooting, tuning, candidate selection/adoption, actual circuit scoring or new predictive training.

## Method and lock

Prior H4a-c nominal-Ioff one-axis stencils and algebraic larger projections did not query the actual conditional tail at a coupled shape, H4j/k selected roots on fixed shapes or an input pool, and the direct 9D Pareto optimization did not remove the common threshold degree of freedom. Here the previously saved H4k speed-facing class-A anchor is fixed before output. At the hypothetical F2 cap 2.4012nA, one common fresh frozen-offset-RBF QMC1024 tail evaluation law solves a shared Vth0 root at conservative model P(leak>cap)<=.008. Both algorithms use the same safeguarded bracket, original sampled monotonicity check, finite upper/lower residual and width limits, exact legal/process/support condition, and equal budget of 32 actual candidate-by-Vth risk calls each, including rejected incomplete roots and adaptive derivative calls. This is a numerically narrow finite-QMC root, not exact physical leakage or measured calibration.

The adaptive scheme evaluates eight legal one-sided shape stencils and one threshold stencil on the actual conditional model tail/FD delay; it eliminates the threshold locally via dV/dx=−(partial R/partial x)/(partial R/partial V). One LP minimizes the reduced linearized FD delay over a +/-4%-range joint shape trust box with exact contact inequality, bounded threshold prediction, support cap and linearized nonincrease of raw/stress risks. Predetermined fractions 1,.5,.25 tested only via actual solved legal roots within remaining budget. No adaptive fallback, post-outcome retuning or proxy risk interpolation substitutes for actual model calls. The strong comparator uses predeclared scrambled Sobol directions in the same local input box and exact same threshold solver until charged-call cap. Best model delay under identical raw/F2 eligibility and raw/stress nonregression vs rooted anchor. See LOCK.md for exact pre-output protocol and HELD_LOCK.md for outcome-independent held conditions written after freezing development winners.

## Development conditional screening (single common QMC1024 bank)

| Metric | Shared rooted anchor | Sobol | Implicit-gradient LP |
|---|---:|---:|---:|
| Charged risk calls (includes anchor8) | 8 | 32 | 32 |
| Verified nonanchor roots | — | 2 | 1 |
| Incomplete root charged, not qualified | — | 1 | 1 |
| Best FD reference-relative gain (%) | 15.819140 | 16.192691 | 16.789975 |
| Best FD p99 delay proxy (ps) | 6.704047 | 6.674298 | 6.626731 |
| Old strict passes | 0 | 0 | 0 |

56 actual calls total, each QMC1024 plus the three conditional caps and 13-node FD delay. Shared anchor physically reused once, both charged. All finite legal candidate×Vth evaluations, 56 private atomic receipts. Root anchor bracket width 1e-6V, probability residual 7.32e-7. All eight shape derivatives movable/legal, slope finite decreasing, LP predicted gain 1.05889pp vs anchor; actual coupled solved candidate gain improved +.97083pp vs anchor and +.59728pp vs matched Sobol. Both arms spent exactly their 32 charged calls; Sobol verifies more shapes because adaptive spends calls on derivative acquisition. Adaptive development passed prelocked +.30pp material criterion vs both comparators and raw/stress nonregression. This is one specific local search and finite QMC tape, not optimizer superiority across random laws. Old strict unchanged and no strict home.

## Frozen fresh held model-helper verification

After development, exact adaptive candidate, Sobol winner and shared rooted anchor frozen, no rerooting. Four new supplied nonlinear helper MC tapes of 2,000 draws per design/reference and each of both offset_RBF and B_RBF checkpoint-only carriers; 24 candidate plus 8 reference calls = 64,000 modeled memberships, identical paired tape hashes across all cells, all valid. Two new QMC4096 conditional scrambles across both related carriers and three candidates (12 evaluations).

| Held diagnostic | Rooted anchor | Matched Sobol | Adaptive LP |
|---|---:|---:|---:|
| Raw empirical p99<=3nA (/8) | 8 | 8 | 8 |
| F2 hypothetical raw cap (/8) | 6 | 6 | 6 |
| QMC conditional raw and F2 pass (/4 each) | 4 | 4 | 4 |
| Worst model-reference helper gain (%) | 15.373866 | 15.744165 | 16.283383 |
| Best model-reference helper gain (%) | 16.844893 | 17.236239 | 17.774575 |
| Old conditional strict all-model/tape | 0 | 0 | 0 |

Adaptive paired reference gain superiority against the exact Sobol selected row **minimum +.452747pp** and against anchor **minimum +.874128pp** across every model/tape membership (material gate passes on all). Conditional raw and stress nonregression passes across all four QMC carrier/scramble memberships. However the adaptive row, like both comparator rows, fails hypothetical F2 empirical cap in 2/8 model/tape memberships. Its empirical old-stress exceedance count exceeds anchor on 2/8 and Sobol on 1/8 memberships (max +1 draw of 2000). Both violations fail prelocked material-and-robust held gate, no threshold relaxation. Conditional risk numbers do not imply empirical safety; old strict remains untouched. No evidence of true device/circuit safety or hidden score. This is encouraging model-relative raw-speed efficiency from constrained simultaneous derivative search but **HOLD_CONFIRMATION_STOP**, no more same-family shape/target tuning absent new physical evidence or explicit user direction.

## Reproducibility

Original LOCK.md and audit.py fixed before outputs, development file private includes all charged receipts and exact selected identities. HELD_LOCK.md and held.py set before held output; 32 independent private receipts fixed per model/tape/row with source/lock/candidate digest binding. No restart or extra evaluated candidates; preserve exact same records. Public summaries and implementation are safe aggregate only; all PRIVATE_* receipts/digests/metrics and candidate geometry stay private. No model fitting. Development and fresh held computation recorded separately.
