# SRAM multiobjective optimizer: nested Monte Carlo fidelity diagnostic

**Model-only decision diagnostic; no change to old strict guard or selected candidates.** The equal-budget NSGA-II-style search found an apparent area advantage in the 256-draw pilot, but both locked search portfolios failed all four independent 2000-draw confirmation tapes. That experiment confounded sample size, realized tape and optimizer selection. This follow-up isolates the effect of sample count *within the same realized bank*; it does not identify the full cause of the previous pilot optimism or validate any official score.

## Locked method and exact replay

Before new outputs, fixed the full ten selected Sobol/Pareto designs and the five earlier H5h reserve designs. Replay only their four existing 2000-draw held-bank seeds each and the two existing preferred AVT scenarios. All 120 original full-call metric vectors, variation-tape digests and support-box exit counts matched exactly. Eight previously used seed tapes across two banks, no new designs or seed tapes, 240,000 replayed model draw memberships solely to retrieve the arrays previously evaluated; no model fit or independent new evidence. The original archive and candidate lock remain unchanged. All results raw empirical primary paired-mode classification under the original RM6/WM6>=0 mV, median read>=30 µA criteria.

The supplied helper samples each role's component arrays sequentially. Invoking it for 256 at a seed is **not** taking the first 256 of the output for a 2000-draw call with that seed. Here we calculate fixed nested first 256, 512, 1024 and all 2000 rows of the existing 2000 bank's returned arrays, and seven consecutive disjoint 256-row blocks inside its first 1792 rows. Both preferred modes use the same row indices. We never select the best block. “False pass” and “false reject” below mean disagreement with the same full empirical bank, not physical failure or a proven safety guarantee.

## Prefix classification

Counts pool 60 candidate/tape pairs: 40 pairs of the two new search portfolios (all 40 full-bank negative); 20 of the reserve (13 full-bank positive and 7 negative). Thus 47 full negatives and 13 positives overall. The old reserve is a purposively selected contrasting bank, and these counts are not population error estimates.

| Draws per subset | TP | TN | FP | FN | agreement | FP / full-negative | FN / full-positive | WM6 mean absolute difference, mV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 42 | 5 | 1 | 90.00% | 5/47 | 1/13 | 11.54 |
| 512 | 12 | 45 | 2 | 1 | 95.00% | 2/47 | 1/13 | 4.87 |
| 1024 | 11 | 45 | 2 | 2 | 93.33% | 2/47 | 2/13 | 2.55 |
| 2000 | 13 | 47 | 0 | 0 | 100% by definition | 0/47 | 0/13 | 0 |

WM6 refers to the minimum summary across the two modes. Its pooled mean subset minus full-bank difference is +4.97, +1.86 and -0.22 mV for 256, 512 and 1024 respectively. RM6 and read current met the raw threshold at *all* subset memberships; WM6 alone limits the raw decision in these designs. On the 40 all-negative new search pairs, first 256 falsely passed 3 (2 Sobol/1 Pareto), first 512/1024 passed none. Yet H5h reserve subset mismatches persist even at 1024: 2 false passes and 2 false rejects. More draws narrowed metric error but did not monotonically improve classification on this finite bank.

## Fixed blocks

The 7 fixed nonoverlapping blocks yield 420 candidate/tape/block memberships, **not** 420 independent experiments (draws and candidates share banks and mode pairing). Overall agreement 367/420=87.38%, FP 31/329 full-bank-negative memberships, FN 22/91 full-bank-positive. Per-block FP totals pooled across the three policies = 5/3/4/4/8/4/3, FN = 1/6/4/2/0/6/3. For previously selected H5h reserve specifically, agreement 95/140=67.86%; false passes 23/49 and false rejects 22/91; both error directions occur. For fresh search locked candidates, 8/280 subset memberships passed despite full negative. This block view rules out interpreting the particular nested first256 result as stable. It does not quantify independent uncertainty; even the full 2000 empirical result lacks actual oracle validation.

## Decision implication

256 alone is too weak as an acceptance criterion for these near-margin settings. Increasing fidelity and re-evaluating locked candidates before any adoption is important; these data do not certify 512 or 1024, establish a universal cutoff or justify retroactively tuning selection. A future efficiency study could compare **predeclared** adaptive allocation to sensitive WM6 rows with fixed-budget baselines only if there is suitable held evaluation material. No new threshold implemented, no candidate/guard change. Data from the original 2000 bank merely reused as arithmetic reference; these results remain conditional on frozen model and two existing preferred development scenarios, not official results.

All 996 separate scalar arithmetic checks on safe aggregate totals, nested first-block identity and weighted means passed, with no added helper calls. Reproduce via audit.py from the existing authorized private work tree; verify.py checks only aggregate. Output contains no raw draws, IDs, private hash strings or coordinates.
