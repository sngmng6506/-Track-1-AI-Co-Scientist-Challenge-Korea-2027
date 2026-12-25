# R25 — data-led physical feature discovery
Remote locked plan f25357dd132aeb0c7d76f1609d1264445fad1889. 2,400 supplied simulator-generated nominal rows; n/p 1,200 each. Fixed hash and R7 development views (not independent confirmation), all eleven raw CPs, four primary cells per target. The labels have extraction-like noise; no physical silicon truth. No new MC, hidden evaluation or candidate changes.

## Result
Only K passes all four prespecified gates (1/11 CPs; 4/44 marginal gates).
| Cell | H1 ln-MAE | H2 ln-MAE | H3 ln-MAE | Reduction vs H1 |
|---|---:|---:|---:|---:|
| hash n | .023028 | .009543 | .009442 | 58.56% |
| hash p | .024899 | .008463 | .008402 | 66.01% |
| R7 joint n | .023458 | .010472 | .010842 | 55.36% |
| R7 joint p | .026514 | .008528 | .008367 | 67.84% |

H2 uses log perimeter, log Lg, logN, log(Tsh/Lg), Vth0; H3 is all eight transformed raw geometry features. H2 is nearly tied with H3. The derived empirical exponents are per 1.0047–1.0103, Lg −.1596 to −.1506, Tsh .2743–.2872. The initial inverse-Lg carrier is largely canceled in these fitted models. The log ratio adds thickness information; it is not evidence of a nonlinear interaction or a causal transport law. K is the supplied compact-model drive coefficient, not independently measured mobility. Geometry-dependent mobility and nonideal transport are already established (Dasgupta et al., DOI 10.1109/LED.2020.2967782; Electronics 2023 DOI 10.3390/electronics12061487). Neither numerical exponents nor extrapolation are established physically.

Rx and Cfr improve against H1 but fail against H3 (Rx 10.05–11.97× H3 error; Cfr 2.45–2.98×); no other CP passes. Broad Rx coefficients favor Tis and extension doping; broad Cfr residual favors ksp and spacer thickness. These are descriptive predictive associations. Do not promote the weaker constrained features.

Independent audit reproduced 86,164 held predictions (relative error ≤1.11e-15), 176 regression-block KKT checks (≤4.356e-12), all 44 gates. Exact shared code SHA 2fdd01e5f5dd87c05fda85d51452781c0ccaf1b1edaca8d0f7eaed365c49c122; synthetic 44/44 checks, two prefit failures preserved. Local detailed source/metrics: round25_{drive,resistance,capacitance,electrostatics,audit}/REPORT.md, round25_shared/PLAN.md.

Next: matched K-only substitution, held observable I–V and leakage, stronger broad control. Raw-label improvement does not imply current or circuit gain. Existing portfolio remains unchanged.
