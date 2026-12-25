# Direct Vt0-only KRR: retained negative finding

The held oracle sensitivity identified Vt0 as the largest remaining error source. This does not imply that directly regressing Vt0 is the best predictor. On the same ten previously reused nominal TRAIN views (2,137 held memberships), a prelocked scalar recovered log Vt0 cubic ridge and fixed KRR residual learned solely from each train complement were compared with bounded-leakage-coordinate B and B_RBF. Exact geometry/ID disjoint, other six compact parameters bitwise unchanged, all physical/monotonic/cross-bias closure valid. Prior archive fingerprints exact.

| Equal-view metric | B | B_RBF | Direct log Vt0 cubic | Direct log Vt0 + KRR |
|---|---:|---:|---:|---:|
| composite | .01787441 | .01332426 | .13696862 | .10729720 |
| IV | .02428908 | .01794984 | .19281115 | .15100180 |
| CV | .00050451 | .00040731 | .00252836 | .00198880 |
| half-Vg IdVd MARE | .00454836 | .00327610 | .03748336 | .03051826 |
| natural-log Vt0 MAE (descriptive observed-label recovery) | .00317005 | .00255938 | .00994840 | .00816536 |
| p95 Ioff absolute decade | .02071502 | .01595126 | .10812617 | .07849395 |
| p95 Ioff optimism decade | .00576522 | .00392314 | .10032208 | .07118058 |

KRR helps the direct Vt0 cubic but materially worsens against B_RBF: roughly 8.05× composite and 9.32× half-Vg error. All 10 cells failed complete gates; Vt_RBF passed 59/120 diagnostic gates vs B_RBF and 60/120 vs B, pooled decision 0/4 vs B_RBF. Continuum safe optimum .82794→.76167, conditional regret .00009395→.00086688. High-Vth half-Vg MARE ~10.35% n and 12.20% p for direct threshold KRR versus B_RBF ~0.782% and 1.040%. Keep bounded Ioff latent rather than the direct recovered threshold target. Sensitivity to a held oracle is not predictive learnability, and no actual competition score or decision improvement is claimed. No new architecture sweep recommended from this negative result.

Reproduce with prior local starterkit, latent_kernel/latent_kernel_aggregate.json and its dependencies; public checkout may require regenerating that previous full aggregate. Run vt_direct.py. Aggregate only; no raw observations, predictions, coordinates, or model parameters included.
