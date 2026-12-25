# H4c joint thinner Tsh / higher logN observation: sparse p support, no n balanced improvement

Hypothesis: jointly reduce sheet thickness and increase source/drain extension doping to trade electrostatic control against transport resistance. Distinct from prior single-knob secants and prior model-only SRAM doping direction. On 1,200 devices per polarity, freeze input-only nominal-process-legal pairs showing Tsh decrease .25–.75 nm and logN increase .10–.30 (0.5–1.5× supplied official step sizes); all six other coordinates range-normalized and nuisance max≤.15, L2≤.25 and no greater than normalized joint target displacement. Additional Vth0 difference≤.025V. No adaptive expansion, no outcome-based matching.

| polarity | legal inputs | joint-band pairs | nuisance-rule eligible | disjoint selected | status |
|---|---:|---:|---:|---:|---|
| n | 1184 | 41858 | 20 | 19 | qualified |
| p | 1179 | 42097 | 9 | 9 | below locked 10 |

Only qualified n pairs were scored; **no p response columns opened.** Nuisance/target normalized displacement median .61 n/.62 p, median absolute Vth0 difference 7.9/11.5mV. Thus even qualified n pairs contain non-negligible geometry/work-function variation and are not separate causal effects or observed same-leak retunes.

## Qualified n pairs: signed target minus baseline means
| quantity | mean difference | favorable/descriptive direction |
|---|---:|---|
| supplied SS (mV/dec) | −.408 | lower 16/19 |
| derived DIBL proxy (mV/V) | −1.812 | lower 16/19 |
| log10 summed extracted CP resistance | −.00835 | lower 13/19 |
| log10 Ieff curve proxy | −.00768 | higher 9/19 |
| log10 Ion | −.00850 | higher 8/19 |
| log10 endpoint load term | +.00242 | lower 8/19 |
| log10 cap/drive ratio proxy | +.01010 | lower 9/19 |
| log10 Ioff | −.05610 | lower 9/19 |
| log10 full-drain current, Vg=.10/.20 | −.04807/−.04389 | higher 10/19 each |

Observed Ioff mean decreases but median is slightly positive (+.00306 decade); Ieff and cap/drive ratio worsen on average. **0/19** jointly exhibit nondecreased Ieff, nonincreased load, and nonincreased Ioff. SS/DIBL and resistance trends are consistent with a plausible electrostatic/transport tradeoff within these matched rows, not proven mechanism: resistance is extracted noisy CP, DIBL proxy derived from supplied Vtlin/Vtsat, drive and load are sampled-curve proxies. They do not represent real FO3 or conditional same-leak improvement.

**STOP:** p support threshold was not met and n descriptive results contain no balanced drive/load/leak gain. No relaxed matching, further dosage search, model learning, new simulator/circuit observation, actual score, or candidate change. Preserve negative support and tradeoff findings for practical research plan. Required evidence remains actual matched two-knob response with fixed other geometry or independent circuit-compatible evaluator.

Reproduction: joint_observed.py plus LOCK.md and INPUT_LOCK.sha256. The private pair-lock and exact aggregate are not public. compact_summary.py emits public_compact.json with aggregate counts/hashes, rounded matching medians, qualified n response summaries only. Complete independent rerun and compact regeneration reproduced byte-for-byte. No rows, candidate coordinates, IDs, paired outputs, or weights released.
