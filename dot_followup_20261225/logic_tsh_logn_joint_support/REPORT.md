# H4c — fixed Tsh−.5 nm/logN+.2 joint input support, before any retune

The original frozen 16 risk-first anchors are kept private. Only two prespecified directions are examined: logN+.2 alone and simultaneous Tsh−.5 nm / logN+.2. Widths, other nominal shape coordinates, and original Vth0 fixed. No circuit, current, model, actual MC or tuned Vth0 evaluation. Exact prior H4b original and Tsh-only geometry support fingerprints reproduce. All illegal nominal endpoints are rejected; no clipping and no candidate replacement.

## Matched legal geometry support

| Fixed variant / matched baseline | Legal of 16 | 7D both NN (base→variant) | 8D both NN unchanged Vth (base→variant) | Mean analytic geometry-box exit (base→variant) | Class A/B support (base→variant) |
|---|---:|---:|---:|---:|---:|
| logN+.2 |13|13→13|12→11|30.875→30.875%|13/11→13/11|
| joint Tsh−.5 / logN+.2 |11|11→11|10→10|28.792→36.360%|11/10→10/6|

All process contact tests pass. The legal joint subset has eleven designs, not the earlier Tsh-only legal twelve. On this matched eleven, adding logN+.2 to the changed Tsh geometry restores 7D empirical both-polarity NN support 10→11 and frozen-Vth 8D support 6→10 (four recovered, zero lost). The mean geometry exit and class A/B support are identical to the Tsh-only counterpart because logN is not among the supplied perturbed coordinates. Compared with the original same eleven designs, the joint shape changes increase mean box exposure by **7.568 percentage points** and lose one original A and four original B support passes. Geometry support is based solely on input proximities and exact nominal box probabilities, not measured risk or yield.

Using the previous exact analytic common-Vth0 support interval intersection (each n/p q90-ball induces a Vth interval; union per carrier, intersection with legal [.25,.50]), all 13 legal logN-only and all 11 legal joint designs have some nominal both-polarity 8D-supported Vth0. Eleven of the thirteen logN-only and ten of the eleven joint designs have some supported value above original; all have some below. On the matched eleven Tsh-only counterparts, above-original support exists for seven, and adding logN+.2 raises that count seven→ten. Mean total common supported interval length on joint legal11 rises from 213.20mV (Tsh-only) to 233.22mV (joint). This is only empirical input availability, not existence of a same-risk Vth0 root, favorable delay, true circuit model or proof that moving Vth above/below improves the decision. No Vth value is selected.

## Geometry-only observed joint direction availability

A direct controlled pair requires the same six non-target input coordinates and fixed windows (.5–1.5× each signed step, with opposite Tsh/logN signs). Approximate pairs use earlier H4a normalized nuisance max .15, L2 .25 and no larger than joint target displacement. Both endpoints legal. Local pairs must be in the same frozen risk-first anchor's 8D q90 neighborhood and within ±.025V of its original Vth0; separate stricter endpoint Vth difference ≤5mV. Matching locked without any labels.

| Count | n | p |
|---|---:|---:|
| Exact globally controlled joint pairs |0|0|
| Approximate global eligible / disjoint pairs |23/22|13/13|
| Both high Vth0≥.45 V disjoint |3|2|
| Anchor-local eligible / disjoint |0/0|0/0|
| Anchor-local plus ≤5mV Vth difference eligible / disjoint |0/0|0/0|

The global approximate joint counts exceed the earlier ten-pair minimum, but the high-threshold subset fails it and near the actual anchors no pair exists even before applying strict threshold-control or disjoint matching. Global geometry-confounded secants cannot establish this local mechanism, let alone verified low-gate drive recovery under equal leakage. No observed response read in this worker.

**Disposition:** Joint logN adjustment has a measurable input-NN recovery versus Tsh-only on the matched legal subset, but does not repair geometric box exposure or provide observed local directional evidence. No actual circuit constraint can be promoted from these input-only findings. Preserve previous guards and independent evaluation requirement. Source, prospective lock, prior hash manifest, aggregate counts and reproducibility evidence; no coordinates, design IDs, per-point Vth intervals or model artifacts.
