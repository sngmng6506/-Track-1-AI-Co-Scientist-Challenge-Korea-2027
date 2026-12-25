# Track 1 — stronger predictive baselines and verification-budget replay (2026-12-25)

All comparisons are retrospective on supplied training observations and fixed held design pools, not calls to hidden simulator, changes to the final candidate set, new MC, or official score. Query charges count archived row-cap memberships, not physical wall time. Overlapping views/caps are not independent observations. Preserve R11/R19 and all prior acceptance contracts.

## 1. Actual organizer architecture and stronger direct-curve competitors

Exact starterkit CompactNet architecture and defaults (64×64 tanh MLP, alpha 1e-5, seed0), with train complements only, compared against original B in ten fixed evaluations (2,137 overlapping memberships, original six and Vth four). B reproduced previous curve fingerprints exactly; both zero invalid. B wins all ten cells on each of the three Task1-like metrics: Id–Vg log error .06127739 → .00221739 decade (96.38% decrease), positive Id–Vd relative error .08542222 → .00264042 (96.91%), Cgg relative error .02449158 → .00050451 (97.94%); p95 Ioff .3892201 → .0207150 (94.68%). This is a strong comparison against the organizer's deliberately simple baseline architecture, not an official score or R11 comparison.

Same-capacity direct cubic Ridge on the 56 informative transformed curve coordinates, same log-geometry features, train-only scalers, alpha=.1 and two structural zero currents, gives a more discriminating comparator. Primary six+W/opposite four views (1,873 memberships): composite .0895365 direct versus .0142209 B, IV .0743551 versus .0193946, CV .0119899 versus .00038734. Separate aligned ten (original six+Vth four, 2,137 memberships), direct vs B: IV .112343 → .024289 (78.38% decrease); CV .0208796 → .000504508 (97.58% decrease); composite .144494 → .0178744. Direct 2,078/2,137 any curve monotonicity violations, B 0 (direct Cgg relative adjacent decrease >.1% in 1,956 memberships, max61.48%; supplemental descriptive magnitude). Direct p95 Ioff .0207409 vs B .0207150 nearly identical. Aligned top-five continuous oracle inclusion 83.223679% direct vs 83.224535% B; nine-cap grid equal. Therefore nominal ranking improvement **does not follow from physical carrier alone**. Its advantage is consistent full curves and compact parameters usable for downstream circuit calculation.

A fixed Gaussian residual kernel (median training-only standardized geometry pair distance, lambda .001) on direct cubic trend, with no tuning, improves many nominal decisions but not coherent full curves. Primary 1,873 memberships: B composite .01422087 vs RBF .07583823, B IV .01939458 vs .06156024, CV .00038734 vs .01043942, B composite wins 10/10. However B p95 Ioff .012946 vs RBF .009222; continuous safe-optimal 94.9516% vs 95.3468%, false selected .93827% vs .63701%, missed .007021% vs .002091%; neither zero-miss gate. RBF 1,746/1,873 Cgg monotonic membership failures, 23 low-drain IdVg decreases (1e-10 log tolerance); B 0. No CP compatibility claim.

Supplemental magnitude check, aligned 2,137 RBF memberships: per-row largest adjacent Cgg decrease median 2.241%, p95 28.354%, max56.679%; 1,332 memberships have >1% decrease. Low-drain IdVg max decrease47.772%, 116 memberships >1%. These are material model-grid consistency defects, not just floating-point roundoff.

Separate locked Vth4 appendix used identical hyperparameters: B composite .0270926 vs RBF .2096303, p95 leakage .0321126 vs .0241751. Aligned ten B composite .0178744 vs RBF .1294710 (B 7.24× lower, all ten); p95 Ioff .0207150 vs .0159652; continuum safe-optimal 82.5538% vs 82.6036%, false .64342% vs .46919%, missed .007685% vs .002091%, conditional regret .011148% vs .009437%. Both equal on nine-cap grid (73 optimal, 17 correct abstention). The stronger direct kernel challenges any nominal-selection superiority claim. It motivates a *separate* task-specific leakage-head correction while retaining the physical carrier; no method adoption from these comparisons.

## 2. Equal-budget archival verification

Rank predicted-eligible rows by predicted Ion, reveal archived Ion/Ioff for at most k rows, choose best observed feasible row or abstain. All 90 fixed view×cap memberships, 73 truly nonempty, 17 empty. No future true labels for candidate ranking or recycling across memberships.

| Method | k | Charged rows | Infeasible queries | Feasible picks | Exact held-pool optima |
|---|---:|---:|---:|---:|---:|
| cubic | 1 | 74 | 3 | 71 | 67 |
| B | 1 | 73 | 0 | 73 | 73 |
| cubic | 3 | 219 | 8 | 73 | 70 |
| B | 3 | 218 | 4 | 73 | 73 |
| cubic | 5 | 361 | 11 | 73 | 70 |
| B | 5 | 359 | 5 | 73 | 73 |

B k1 matches number of feasible selections at cubic k3 with 73 vs 219 hypothetical charges and more exact optima; not actual TCAD savings or newly established grid superiority (earlier grid top-one result already known). One deterministic hash-order eligible-list control hits 2/73 exact at k1 in both arms; B k5 9/73 exact. This is not a randomized performance distribution.

Exact log-threshold continuum partitions 3,462 intervals at the union of actual and predicted leakage breakpoints, weights normalized per cell and cells equally. Nonempty mass 83.5000%.

| Predictor | k | Mean charges per cap | Exact optimum mass | Upper-decile hit mass | Missed-feasible mass |
|---|---:|---:|---:|---:|---:|
| cubic | 1 | .835871 | 77.6053% | 81.2872% | 2.194399% |
| cubic | 3 | 2.466834 | 80.8081% | 83.4791% | .00252286% |
| cubic | 5 | 4.061601 | 80.8724% | 83.4791% | .00252286% |
| B | 1 | .834981 | 82.5538% | 82.8057% | .645362% |
| B | 3 | 2.465895 | 83.2245% | 83.4433% | .00768531% |
| B | 5 | 4.058850 | 83.2245% | 83.4433% | .00768531% |

Compared with cubic k5, B k3 uses 39.29% fewer hypothetical charges and 2.35218pp higher optimum mass, but misses +.00516pp and upper-decile −.03578pp; **not dominance**. B k1 has even more missed feasible mass. B k3→k5 adds charges without outcome gain on these cells. Equal budget 3/5 retains n-joint and p-lowVth misses. B infeasible-query rate k1/3/5 .77058/.57620/.47012%; anchor 2.7294/2.2334/2.0010%. Verified selected rows mechanically satisfy archived constraints, not a future reliability claim.

Fixed 3 B + 2 unique cubic portfolio (fill unseen B then cubic to capacity five) on same 90 grid conditions yields 361 charges, 13 infeasible (3.601%), 73/73 exact; B-only 359 charges, 5 infeasible (1.393%), 73/73 exact. At continuous caps the portfolio eliminates misses (.00768531%→0) and reaches exact optima conditional on nonempty 99.6701→99.9799%; improves best observed safe outcome on .258697% cap mass, never worsens. But unsafe query rate .47012→2.29155% and expected unsafe charges .01908→.09309 (4.88×); average overall charges 4.05885→4.06225. This is a cost/performance tradeoff, not broad promotion. Use only where offline evaluations are cheap and safe; no claims for real physical evaluations. Existing fallback remains unadopted.

## 3. Prior art and narrowed research claim

Top-k verification-budget curves are established: [Trabucco et al., Design-Bench, ICML 2022](https://proceedings.mlr.press/v162/trabucco22a.pdf) uses fixed oracle budgets; [Yao et al., GABO, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/4dd0a016d7d253d02473e4778414ab0b-Paper-Conference.pdf), Section 5.1 and App. B.8, compares surrogate top-k followed by evaluations; [Wang et al., IEEE Trans. Cybernetics](https://ieeexplore.ieee.org/ielx7/6221036/8660597/08327940.pdf#page=4) describes surrogate prescreening of objectives and constraints. [Tan et al., ICLR 2025](https://openreview.net/pdf?id=sb1HgVDLjN) emphasizes ranking for design performance rather than MSE alone. This result is task-specific empirical evidence, not a new screening algorithm, regret metric or sample-complexity theorem. An actual validation program would prelock unknown designs and legitimately acquired high-fidelity evaluations; report failed queries, fit/prediction cost, abstention, actual performance and runtime together.

## 4. New targeted hybrid: residual kernel only in bounded leakage latent

Motivated by the preceding direct-kernel result, lock a **single exploratory new model**, not an independent confirmation. Same 2,137 memberships, original six plus Vth four. Fit B's original latent-head cubic ridge on training complements, Gaussian KRR with same median train geometry distance and lambda .001 on the standardized latent training residual. Add the correction only in the scalar latent; apply original smooth bounded transformation, invert Vt0, regenerate all curves from shared CP. All other six recovered CP exactly preserved, no clipping or curve-by-curve correction. Independent process rerun aggregate bytes identical.

| Equal-view errors | frozen B | hybrid |
|---|---:|---:|
| IV | .02428908 | .01794984 |
| CV | .000504508 | .000407310 |
| Composite | .01787441 | .01332426 |
| p95 absolute log Ioff | .02071502 | .01595126 |
| p95 optimistic log Ioff | .00576522 | .00392314 |

IV −26.10%, CV −19.27%, composite −25.46%, absolute leakage p95 −23.00%, optimistic p95 −31.95%; 10/10 IV/CV improvements, 9/10 absolute p95 improvement, all 10 optimism improve. Zero invalid, monotonic/cross-bias violations and identical-bias mismatch. Grid unchanged. Continuous safe-optimal mass 82.55383→82.79389%, false .643422→.477025%, miss .007685→.002094%, regret .0111477→.0093949%. All equal-view gates pass, 106/110 cell gates pass. **Full gate FAIL:** n-joint zero-miss fails, n-lowVth and p-lowVth false nonincrease fail, p-joint absolute p95 improvement requirement fails. Keep frozen B as previous option; hybrid promising but no adoption, no hidden truth, no new perturbation/risk validation. A first code invocation failed due to scalar shape broadcasting, corrected before any held-cell scoring. No model or criterion change.

Related residual correction is also established: [Lee et al. 2025, BSIM + error-correction NN](https://doi.org/10.1002/aisy.202400571) and [physics-aware TCAD-to-experiment CNTFET 2026](https://doi.org/10.1007/s44275-026-00056-5). Restrict contribution to placement of residual in reachable leakage coordinate preserving shared compact-parameter closure, with task-specific empirical checks. No claim of general hybrid residual modeling novelty.
