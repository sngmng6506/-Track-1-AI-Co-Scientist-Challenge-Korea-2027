# Fixed risk-first shortlist: the half-gate current deficit is predominantly electrostatic in the participant model

**No new design, no changed risk cap, and no transplanted CP combination is treated as feasible.** Exactly the prior frozen 16 risk-first designs and same public reference, both unchanged offset_RBF and B_RBF; original support A=16/B=12. Existing four nominal bias-current ratio means and complementary leakage ratio means independently reproduced to <=1e−10. No new risk integration, scoring evaluator or MC. All exact current calls and CP counterfactual combinations finite, positive; original and all-reference arrays reproduced exactly.

At each of I(VDD/2,VDD), I(VDD,VDD/2), and I(0,VDD), compare the exact supplied `ids` and `id_int` using original learned CPs. Evaluate all eight CP blends of Vt0, (dibl,n) and (K,Rs) between each candidate and its own model reference, keeping candidate geometry and other CP unchanged. The mixtures do not correspond to a known realizable device. Mean signed 100×natural-log current ratio and Shapley contributions are arithmetic attribution; grouped 2-player attribution need not be identical to summing separate 3-player Shapley entries.

| Offset class A | n half-gate full-drain | p half-gate full-drain | n high-gate half-drain | p high-gate half-drain |
|---|---:|---:|---:|---:|
| Mean current/reference | .67170 | .70453 | .92596 | .95190 |
| Vt0 100ln Shapley | −16.871 | −15.910 | −1.895 | −1.765 |
| DIBL/n 100ln Shapley | −19.181 | −18.589 | −.533 | −.474 |
| K/Rs 100ln Shapley | −6.103 | −3.392 | −5.670 | −3.036 |
| Intrinsic current ratio 100ln | −45.427 | −41.367 | −9.442 | −6.542 |
| Series attenuation ratio 100ln | +3.272 | +3.476 | +1.344 | +1.267 |

The 2-group electrostatic contribution for half-gate current is −36.052/−34.499 n/p, about 85.5/91.1% of the signed total log loss. Series attenuation ratio offsets rather than explains part of the intrinsic half-gate loss. High-gate loss predominantly K/Rs. Class B and B_RBF show the same qualitative decomposition. The zero-gate off-current difference is more dominated by slope/DIBL than the half-gate loss: class A n/p slope/DIBL 100ln contributions −61.839/−60.772, Vt0 −21.851/−20.674, K/Rs −6.327/−3.548. These quantities are differences between model predictions, not causal estimates, identified physical parameter changes, or evidence of unobserved device variability.

## Nominal leak/drive tradeoffs in artificial CP restorations

Swap both n/p groups simultaneously back to each own model reference. Class A offset means (ratios to original candidate currents/leakage):

| Artificial group restore | n half-gate gain | p half-gate gain | Nominal INV leak ratio | Both half-gate currents reach own ref |
|---|---:|---:|---:|---:|
| Vt0 only | 1.258 | 1.247 | 1.379 | 1/16 |
| DIBL/n only | 1.215 | 1.207 | 1.923 | 4/16 |
| K/Rs only | 1.069 | 1.039 | 1.054 | 0/16 |
| All electrostatics | 1.484 | 1.463 | 2.333 | 3/16 |
| All current groups | 1.563 | 1.506 | 2.441 | 16/16 |

Class B electrostatics-only half-gate gains 1.558/1.541, nominal leak multiplier 2.377, both currents reach ref 2/12. B_RBF results closely match. All virtual nominal leak values below both static cap numbers 3nA and 3nA/1.35, **but the constraints concern p99/tail risk not nominal leakage**. The unchanged actual candidate nominal leakage cannot validate these virtual mixtures under variation; no inherited stress/raw/scenario pass. Nor does the Vt0 restoration result imply reducing allowed Vth0 by a specific amount: CP Vt0 is extracted/model output, not exclusively the input Vth0 knob. Separate DIBL/n restoration is less favorable average nominal Ioff tradeoff, despite similar low-gate improvement, but nonlinear geometry relations and shared complementary design preclude treating groups as freely controllable.

Practical next observation: measure or obtain organizer-compatible matched n/p I(VDD/2,VDD), I(VDD,VDD/2), and I(0,VDD), gate sweep transfer at two drain voltages, and equivalent C–V/load at the same allowed geometry/threshold and a prespecified physically implementable change. Matched observed bias slopes/drain response plus high-gate drive distinguish electrostatic changes from K/Rs effects, unlike a nominal delay score alone. To resolve the design objective, independent actual FO3 and leakage under same process variation and the unchanged cap are necessary; current swaps cannot establish either. Without an independently justified physical intervention/evaluator, do not repeat virtual CP optimization.

Reproduction: original locked `drive_attribution.py` wrote complete aggregate after checking both models and then hit compact-size assertion; schema/path access retries fixed only prior compact-layout and hash-argument type, no model/lock change. `compact_summary.py` independently projects aggregate to public compact (15,052 bytes) without new simulations. Deterministic compact reproduction verified byte-identical, and all 24 aggregate Shapley / grouped and intrinsic+attenuation sums independently verified. Original full aggregate local; public source, lock/hash and compact means/counts only, no coordinates, IDs, exact CP parameters or model weights.
