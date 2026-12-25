# Equal-Ioff subthreshold-slope idealization on the fixed shortlist — modest changes insufficient

This diagnostic conditions on the original individual n/p nominal Ioff exactly, unlike the prior CP reference swaps that increased nominal leakage. It does **not** evaluate a new legal design or transfer the original leakage-tail acceptance. All 16 previously frozen risk-first designs, same model-generated CPs, two unchanged full-trained carriers (offset_RBF and B_RBF), same geometry/widths, original support A=16/B=12 and nominal/13-node delay proxy replay. No change in risk caps, no MC, no actual scoring.

## Mechanism and numerical invariance

Choose the prelocked virtual n'=1+s(n−1) for s=.9,.8,0. The last is the ideal n=1 limit, not a realistic design target. Keep K,dibl,Rs and all capacitance/other CP fixed. To preserve old Ioff, evaluate the original 64-iteration current root I and its internal biases g=−IRs, d=VDD−2IRs. At this fixed I and d>0 calculate original softplus overdrive w=n PHIT logaddexp(0,[g−(Vt0−dibl*d)]/(n PHIT)). The analytic replacement
`Vt0'=g+dibl*d−n' PHIT log(expm1(w/(n' PHIT)))`
keeps the same overdrive w in the supplied intrinsic current formula, and hence the equilibrium with the same K/series resistance. Stable log-expm1 evaluation used. This independently retunes the learned compact threshold *for each polarity* and directly changes n; neither is an available free design knob under the task's shared geometry/work-function contract.

All fixed virtual arms finite and within strict CP Vt0 interior, no clipping. Maximum original-to-virtual relative individual Ioff difference 5.11e−15 at 64 current bisections; prescribed kit 24-bisection max 5.33e−8 (different initial brackets, numerical only), complementary nominal leakage max 4.45e−8. Load exactly equal. The nominal delay ratio equals the reciprocal-current-sum ratio from the original FO3 formula. To express guard headroom, multiply old model log-p99 proxy by the virtual nominal delay ratio **conditional on unchanged variability penalty**; no virtual variation computation, true risk estimate, or universal bound.

## Results

Offset class A mean current gain ratios at the three virtual transforms:

| Multiplier s on n−1 | n / p half-gate full-drain | n / p high-gate half-drain | n / p Ieff |
|---|---|---|---|
| .9 | 1.10785 / 1.10635 | 1.01306 / 1.01268 | 1.01823 / 1.01798 |
| .8 | 1.22660 / 1.22320 | 1.02595 / 1.02518 | 1.03685 / 1.03635 |
| 0 (ideal n=1) | 2.62394 / 2.58478 | 1.12284 / 1.11816 | 1.20272 / 1.19919 |

B_RBF virtually identical. Half-gate improvement alone has much smaller effect on Ieff, since Ieff also averages the high-gate current.

| Virtual transform | Class A mean delay reduction | Class B mean delay reduction | Best worst-model virtual p99 proxy A / B (ps) | Both-model hypothetical delay passes A / B |
|---|---:|---:|---:|---:|
| .9 | 1.776% | 1.842% | 7.353886 / 7.449548 | 0/16 ; 0/12 |
| .8 | 3.526% | 3.655% | 7.248537 / 7.314264 | 0/16 ; 0/12 |
| ideal n=1 | 16.662% | 17.235% | 6.192804 / 6.192804 | 10/16 ; 12/12 |

Original fixed speed guards 6.60/6.85 ps, baseline best worst-model 7.460305/7.575893 ps. Ten/twenty percent reductions of n−1 are illustrative parameter changes (not demonstrated fabrication-feasible). Their optimistic gain covers only mean 11.7/23.3% of required class A improvement and 14.7/29.2% of class B; no virtual speed passes. The ideal theoretical n=1 shows mathematical headroom under this *specific* fixed CP thought experiment, not a realizability or yield claim. Even nominal Ioff invariance does not imply p99 leakage invariance as process and threshold/slope sensitivities may change; the artificial transforms have no inherited tail pass.

**Decision:** preserve the old speed/risk guards and candidate set; stop treating mild slope-only improvements or ideal n=1 as an actual solution. The next meaningful evidence is measured/scorer-compatible steepening of subthreshold transfer slope plus corresponding actual legal shared work-function re-tuning and observed full/half-gate I–V and load under the same geometry. Real FO3 and same leakage variation law must be measured/validated before a candidate is accepted.

Public output is aggregate-only, no exact CP values/coordinates, per-cell rows or weights. Source, lock and manifest preserved. Fresh process replay checked separately. No push.
