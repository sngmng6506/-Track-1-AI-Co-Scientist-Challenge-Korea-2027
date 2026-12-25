# True-held observed leakage oracle ceiling (separate diagnostic)
Follow-up after identifying threshold-coordinate error as remaining Task1 bottleneck. Exact same archived 10 views / 2,137 memberships; original B and B_RBF fingerprints 0. Use **unavailable observed held log-Ioff**, preserve six predicted compact coordinates, re-invert Vt0 and evaluate all observed held curves. All10 physical/closure valid, maximum absolute leakage log error 5.15e-14 decade. Identical oracle compact vector for B and B_RBF, both share the six predicted coordinates. No tuning, no new model, no circuit claim.

| Model/diagnostic | Composite | Half-gate IdVd relative MAE |
|---|---:|---:|
| B | .01787441 | .454836% |
| B_RBF | .01332426 | .327610% |
| True observed Ioff + predicted six CP oracle | .00165483 | .024928% |
| Held recovered Vt0 + predicted six CP oracle | .00161882 | .020776% |

The leakage ceiling is an 87.58% composite reduction from B_RBF and only 2.22% above the direct recovered-Vt0-only oracle; half-gate MAE falls 92.39%. High-Vth edge n/p true-Ioff oracle composites .001762/.001691 and half-gate MAE .02955/.02946%, compared to B_RBF .024437/.032061 and .7823/1.0400%. Thus improving the *predicted* leakage coordinate is the promising practical direction, while continuing to verify false-safe decision gates. The diagnostic deliberately uses unknown-at-prediction-time observed labels, not an achievable result, generalization guarantee or physical leakage-tail estimate. It cannot justify model adoption. Reproduce by running full task1_bias_diagnostics/bias_diagnostics.py first, then this source; the private full aggregate is a fingerprint dependency.
