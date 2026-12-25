# FO3 speed limitation on the frozen risk-first shortlist

No new nominal design or risk evaluation. The previous 16 supported conservative candidates retained 16/16 modeled stress/raw/scenario passes across both carriers and prior two independent risk tapes, but 0 speeds. We joined each to the same public reference and replayed the existing 13-node log-P99 delay proxy with both Offset and B_RBF. Formula and prior reference/speed fingerprints match <=8.7e−14 ps; the previously fixed class A/B (16/12 eligible) best worst-model delays 7.460305/7.575893 ps remain above speed guards 6.60/6.85 ps.

The kit default delay is T=0.25 VDD CL (1/Ieff_n+1/Ieff_p). Write R=1/Ieff_n+1/Ieff_p. Its previous proxy uses log(T0)+z99*FD_SD_log(T). Thus change against the same-model reference decomposes *exactly* into log(CL ratio), log(R ratio), and z99 times the FD SD difference. This is arithmetic over learned-model outputs, not attribution of true silicon physics.

## Load advantage, drive deficit

| Offset subset | mean nominal CL/ref | mean nominal R/ref | mean Ieff_n/ref | mean Ieff_p/ref | mean nominal leak/ref |
|---|---:|---:|---:|---:|---:|
| A (all 16) | .92383 | 1.09328 | .90663 | .93262 | .42320 |
| B (12) | .91552 | 1.11117 | .89823 | .90987 | .41646 |

Relative to same model reference, class A mean nominal intrinsic load ratio 1.07091, side parasitic load .77316, junction .99037 and fixed wire 1. The favorable load is mainly smaller side capacitance. Offset A mean decomposition of 100 times natural log proxy ratio: load −8.18774, reciprocal-drive +8.63239, FD SD penalty −2.56724, total −2.12259. The three-component exact Shapley of log-P99 ratio from all-reference to full candidate (using counterfactual reference component arrays) gives CL −8.06606, n-Ieff +3.30045, p-Ieff +2.64302. B has the same pattern. Both carriers nearly agree; model B_RBF A log-ratio terms −8.18774/+8.62112/−2.59128. Candidate variation penalty on this proxy is lower, not the principal obstacle.

**Bias-specific current**: Offset class-A mean ratios of I(VDD,VDD/2) n=.92596, p=.95190; I(VDD/2,VDD) n=.67170, p=.70453. The latter half-gate current is 29.5–32.8% lower than same-model reference despite only 4.8–7.4% decrease in the high-gate current. B ratios similar or worse. This identifies an output mechanism to target: retain the modeled side-cap advantage while improving both effective drives, particularly half-gate current. It is not a separately identified physical cause; only 5/16 candidates even have input Vth0 above reference, so lower half-gate current cannot be attributed solely to elevated Vth0. Candidate leakage is lower, but a change to drive may change that leakage.

## Algebraic speed gap: no proposed replacement accepted

Hold the entire candidate load stencil; substitute both n/p Ieff stencils from the same-model reference (not a feasible design). 2/16 A and 2/12 B meet the numerical delay guard in both models, best worst-model delay 6.414186 ps. Replacing load only, either current alone, load plus either current, all reference or leaving all unchanged gives 0 joint delay-only passes. Minimum over all eight hypothetical combinations gives the same 2. This identifies that reference-like combined drive would suffice for a small subset with favorable load, but is **not** evidence these components can be combined under any legal process, geometry or risk constraint; fabricated mixtures have no inherited risk pass. No choice/candidate promotion.

At fixed FD log-delay spread, crossing the guard by a uniform load or symmetric both-drive multiplier alone requires exact ratios. Best/mean algebraic minimum for worst-model A load reduction is 11.53%/15.32%, or symmetric drive increase 13.03%/18.17%; class B 9.58%/12.75% and 10.60%/14.66%. These values explain the remaining sizable performance gap and are not achievable promises. Reference itself above the old speed guards, so simply selecting nominal reference cannot satisfy them. Existing risk and speed criteria and old candidates are preserved.

This is a model-only 13-node FD quantile proxy diagnostic; do not present it as actual p99 MC, actual FO3 score, transfer calibration or true hazard. A meaningful future design test would require a new independently supported mechanism that improves both effective drives at matched risk while preserving parasitics, then the original two-model/seed strict test and eventually a real independent evaluator. Otherwise stop repeating the same proxy search.
