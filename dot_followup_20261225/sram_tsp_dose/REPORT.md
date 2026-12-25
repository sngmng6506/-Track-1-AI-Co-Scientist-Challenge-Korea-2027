# SRAM Tsp-only dose response (post-result exploratory, no optimization)

Fixed historical 96 uniform width controls; only common nominal Tsp reduced by 0.75nm or 1.0nm, with prior −0.25nm reproduced. Same fixed-area widths, offset model, local role-by-role deterministic ±0.1σ stencil and prior variance conventions. The small-step and base aggregate fingerprints match exactly (0.0) in both modes. Legal endpoint counts 90 (−.25), 78 (−.75), 72 (−1.0), illegal nominal rows excluded input-only without clipping. New diagnostic stencil 16,800 scenarios per mode including baseline/small-step; no new MC.

| Tsp step | Legal | kit-area / R19: ≥3mV min-balanced gain + RM6 and read-current nonworse | strict ≥8mV both + ≥31uA + paired |
|---|---:|---:|---:|
| −0.25nm | 90 | 0 / 0 | 0 / 0 |
| −0.75nm | 78 | 25 / 31 | 0 / 0 |
| −1.0nm | 72 | 50 / 52 | 0 / 0 |

All legal pairs at each dose improve RM6, WM6 and nominal Iread in both modes. At −.75, mean min-margin gains +2.768/+2.891mV, max +4.639/+4.759mV, mean Iread gain +2.021µA. At −1.0: mean balanced gain +3.663/+3.827mV, max +6.017/+6.188mV, mean Iread gain +2.688µA. Matched same-legal-pair gains relative to −.25 continue consistently positive (−.75: mean +1.791/+1.869mV; −1.0: +2.666/+2.784mV). Absolute best legal min(RM6, WM6) at −.75 is −12.917mV/+5.376mV and at −1.0 −17.199mV/+1.449mV, different legal subsets, so not comparable as a causal dose decline. Strict 8mV guard never passes. Raw 0mV/30µA point proxy kit 0, R19 new 1 each dose (not actual MC median/sample criterion, no promotion).

**Decision**: evidence that Tsp reduction can alleviate fixed-area read/write model tradeoff, including ≥3mV balanced gains without nominal reading loss, but zero absolute/paired feasibility. Stop at prelocked steps; no extrapolation, further optimizer or gate relaxation. Original candidate family intact; no actual independent hidden evaluator or guarantee. Aggregate-only output.

Independent second-process replay reproduced both mode aggregate JSONs exactly excluding runtime (replay_check.json).
