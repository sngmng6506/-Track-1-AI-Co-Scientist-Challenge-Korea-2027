# Offset threshold adapter: five pre-existing engineering proposals, q1024/q4096
**HOLD; no candidate adoption.** Existing exact B_RBF comparison and offset adapter refit from supplied full nominal TRAIN only; no new design, geometry change, nominal work-function change, actual MC, simulator call or hidden score. Reconstruct exact historic five-proposal recipe solely for replay, verified existing B q1024/raw/stress/delay/support and previous combined proposal fingerprints; original exact B_RBF q1024, q4096 raw/stressed and speed all match archived values at rtol1e-10/atol1e-12. No old outputs overwritten. Nominal/selected existing-node CP preflight: 50 polarity-row memberships, all non-Vt0 CP bitwise equal, threshold difference max .18219mV. Strict nominal threshold and numerical domain checked by adapter, no clipping.

| Conditional integration | Exact B_RBF mean | Direct Vt offset mean |
|---|---:|---:|
| q1024 raw tail | .006425316 | .006446002 |
| q1024 stressed tail | .015826715 | .015898154 |
| q4096 raw tail | .007469475 | .007485617 |
| q4096 stressed tail | .016270127 | .016339008 |

Four of five risk estimates increase and one decreases at each cap/resolution; no pass/fail threshold flips. Raw cap+speed+support jointly remain 5/5 at both resolutions. Strict stressed+speed+support remain 0/5. Minimum stressed estimated risk ratio to target at q4096 **7.515→7.537×**, so no meaningful threshold rescue. Max q4096 absolute risk differences raw 5.12e-5 and stressed 1.51e-4; max absolute speed difference .005627ps (2 improve, 3 worsen; all 5 still meet the fixed speed guards). Support identical because geometry unchanged.

| Measured risk-only wall | Exact B_RBF | Offset |
|---|---:|---:|
| q1024 raw | 1.122s | .158s |
| q1024 stress | 1.066s | .143s |
| q4096 raw | 4.089s | .580s |
| q4096 stress | 4.121s | .552s |
| delay (separate) | .0762s | .00783s |

~7.05–7.48× risk integration and ~9.73× delay wall speedup in one measured run relative to **original exact** B_RBF inversion (not faster intrinsic-inverse comparator); training separately 2.74s and 2.71s. Geometry reconstruction 11.41s is excluded. Runtime is hardware/load dependent, not a certified acceleration or independent benchmark; no repeated search. Offset is a promising device-prediction mechanism, but does not resolve strict circuit-proxy gate in these five and cannot justify actual safety, performance ranking or application. Both risks are deterministic conditional surrogate estimates, not actual MC or real/hidden circuit-tail probabilities; p99 delay is a lognormal-linearized engineering proxy.

Reproduce using authorized local starterkit and original private frozen-proposal artifacts via `python offset_proposal_q4096/replay_offset.py`; previous exact archive (full q4096 result and underlying transfer/legacy artifacts) and source hashes are required. Public aggregate includes only counts, risk/delay summaries, runtime and source hashes, not raw geometry, IDs, nominal Vth, individual point vectors or model weights.
