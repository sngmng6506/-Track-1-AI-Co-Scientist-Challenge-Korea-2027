# Fixed INV shortlist width-balance idealization — STOP

## Conditional mechanism
Existing safe-side model shortlist has 16 frozen nominal geometries and widths, class A support 16 / B support 12. This is an algebraic feasibility check, not model-based width optimization: **no prediction at any changed width**, no risk integration, new candidate or MC. Both original fitted OffsetCircuitModel and B_RBF evaluate the existing nominal CP and original 13-node FD delay proxy, reusing exact old support/class and best worst-model delay fingerprints.

For fixed geometry and load CL, approximate nominal currents Ieff_n=a(Wn+Tsh), Ieff_p=b(Wp+Tsh), with constants computed from original actual model nominal currents. Let S=Wn+Wp+2Tsh fixed, z=Wn'+Tsh. Kit tpd is proportional to F(z)=1/(az)+1/[b(S-z)]. F is strictly convex with unique unconstrained minimum z=S sqrt(b)/(sqrt(a)+sqrt(b)); constrained optimum is this width split projected onto the feasible width interval given kit bounds and fixed width sum. Tested exact baseline kit equation and bounded convex first-order conditions. The junction capacitance sum stays fixed under fixed total W in supplied law; all other load terms are counterfactually held fixed, not demonstrated unchanged. The two model-wise optima are treated separately (optimistically); they need not describe the same realizable design.

## Results
Mean ideal nominal gain 0.410% and 0.409% for offset_RBF/B_RBF; maximum 1.230%/1.231%; 2/16 constrained optima on width bounds in each model. The idealized p99 proxy below multiplies existing p99 proxy by the nominal gain factor with all FD spread unchanged. Original class membership only, no transfer of support or leakage acceptance to virtual widths.

| Original class | Count | Best old worst-model proxy (ps) | Best optimistic separate-model proxy (ps) | Required reduction min / mean (%) | Hypothetical gain mean / max (%) | Guard passes before/after |
|---|---:|---:|---:|---:|---:|---:|
| A (6.60ps) | 16 | 7.460305 | 7.426613 | 11.532 / 15.324 | 0.410 / 1.230 | 0 / 0 |
| B (6.85ps) | 12 | 7.575893 | 7.482701 | 9.582 / 12.748 | 0.459 / 1.230 | 0 / 0 |

The optimistic separate-model gain covers at most 9.55% of any A candidate's required reduction and 12.84% of any B candidate's required reduction; mean coverage ~2.78% / 3.83%. Width rebalancing under this approximation is far below the remaining guard gap. Stop this direction; do not modify existing widths, strict guards, or archived candidates. A new physical mechanism affecting load, drive or variability may not obey these assumptions, so this is not an impossibility theorem or physical upper bound for all geometry design. No actual p99 delay, safety, yield, reference score or hidden performance inferred. No code evaluates the virtual designs.

Fresh-process rerun produced identical aggregate bytes; exact old class support counts and best worst-model delay replayed. Release only source, locks and aggregate, no coordinates, fitted parameters, intermediate per-candidate widths, weights or predictions. No push.
