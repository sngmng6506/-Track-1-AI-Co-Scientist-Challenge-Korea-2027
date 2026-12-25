# Support-only gate-area-preserving geometry exchange — no candidate promotion

The previous fixed-five SRAM nonlinear helper found that the PU=15 nm width lower boundary contributes approximately 75% any-PU-width nominal-box escape. Widening PUs under fixed area improves that one input diagnostic but decisively worsens modeled nonlinear write margin. About 96% of original modeled draws also have a geometry (excluding W) exit, especially upper Lg. We therefore checked **analytical input-only feasibility** of reducing geometric boundary exposure without decreasing any role's nominal mismatch area. No device-surrogate, circuit, extra MC, or candidate optimization is performed here.

## Exact geometry and nominal mismatch contract

Cell footprint uses CPP and PG/PD/PU widths only; these are kept bitwise unchanged. Supplied nominal bounds Lg=[12,16], Tsh=[5,7], Tis=[3,7] nm; independent local Gaussian SDs are .5, .25, .3 nm respectively across five transistor roles. The nominal contact length CPP−Lg−2Tsp−2 can only increase if Lg decreases and Tsp is fixed.

For fixed widths and original Lg=L, Tsh=t, let M be the maximum of the five role widths. When reducing Lg by h>0, the smallest common Tsh satisfying the **nominal** all-role gate-area condition is
`t_new = L(M+t)/(L-h)-M = t+h(M+t)/(L-h)`.
The new area term for any role of width W_j is then
`(L-h)(W_j+t_new) - L(W_j+t) = h(M-W_j) ≥ 0`.
Thus widest-role nominal area is unchanged and every narrower-role nominal area weakly increases. The fixed-coefficient nominal Pelgrom SD is nonincreasing for every role. This condition does *not* preserve actual perturbed gate areas, CP/current, derivative sensitivities, write margins, their means or their dispersions. Neither it nor Tis centering proves model validity at a changed geometry.

For each coordinate, the nominal-box in-range probability of one Gaussian perturbation is the CDF interval mass. The five-role geometry-only joint probability is the product of the three dimension masses to the fifth power; independent width probability multiplies that. Widths remain the same and keep the unconditional width-only escape floor at approximately 75.006% averaged over the five original cells. The exact domain-based quantity is not the measured failure probability or empirical training manifold membership. Hence we also check **the same eight-dimensional empirical nearest-neighbor criterion** as the previous nominal pool, including Vth0 and role-correct W: the re-evaluated unchanged five recover 5/5 previous both-polarity supported rows exactly.

## Fixed legal-pair results (analytical probabilities, percent)

| Prespecified transform | Legal of 5 | Both-pol NN of legal | Geometry-only exit (original matched → variant) | All-dims exit (original matched → variant) |
|---|---:|---:|---:|---:|
| unchanged | 5 | 5 | 95.994 → 95.994 | 98.999 → 98.999 |
| center Tis only | 5 | 4 | 95.994 → 88.316 | 98.999 → 97.080 |
| Lg−.25 + minimum compensating Tsh | 4 | 3 | 95.763 → 84.583 | 98.941 → 96.147 |
| previous + center Tis | 4 | 3 | 95.763 → 59.713 | 98.941 → 89.931 |
| Lg−.5 + minimum compensating Tsh | 4 | 1 | 95.763 → 71.491 | 98.941 → 92.875 |
| previous + center Tis | 4 | 2 | 95.763 → 40.371 | 98.941 → 85.096 |
| continuous conditional support envelope with center Tis (diagnostic only) | 5 | 2 | 95.994 → 51.180 | 98.999 → 87.798 |

For the last row, conditional on a proposed Lg≤L, all-role nominal area requires t' ≥ L(M+t)/Lg−M. The Tsh that maximizes its normal in-range mass is the point closest to Tsh interval center that satisfies that lower bound and the upper bound. Feasible Lg values range from max(12,L(M+t)/(M+7)) to L. This reduces the support-only envelope to one-dimensional bounded maximization of product of Lg/Tsh normal masses, with Tis fixed at its interval center. We check each numerical result against both endpoints and a 1,001-point deterministic grid; no claimed exact numerical optimality certificate, no optimized performance, no candidate coordinates. The five-row means are not directly comparable to a matched four-row mean. Mean geometry-only reduction can be large (44.815 pp in five-row envelope) but total reduction is limited by W and can coincide with loss of prior empirical NN support (3/5).

**Disposition: support numerically improves, but no established practical performance gain; do not promote or run further proxy search.** Earlier Lg increases improved FD write/read margins at cost of read current, and Tsp reductions improved modeled margins/current; Tsh+Lg increases exploited lower effective-area mismatch. Our reverse Lg direction avoids nominal Pelgrom degradation and contact loss only via coupled Tsh, while aggressive alternatives lose nominal input NN coverage and may worsen transport or circuit sensitivities. Tis midpoint by itself reduces all-dims escape by only 1.919 pp, with empirical nominal support declining 5→4. Neither is a validated remedy for the prior failed strict nonlinear gate. Preserve previous strict guards and private candidate coordinates. Actual high-fidelity independent circuit evaluation remains the next meaningful validation rather than more support-only optimization.

Reproduce `geometry_exchange.py` using the frozen five-cell local artifact, authorized kit and previous pool/diagnostic source. `aggregate.json` contains only group-level summaries, not individual geometries or MC draws.
