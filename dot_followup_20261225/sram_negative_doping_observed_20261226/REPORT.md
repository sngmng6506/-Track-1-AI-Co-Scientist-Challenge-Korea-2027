# Shared lower extension doping — observed broad directional support, actual-role HOLD

Prior shared positive doping (+.2/+ .4) reduced reported modeled PU resistance more than PG and worsened modeled write margin despite stronger read current. Task5 does not permit independent role geometry or workfunction beyond role widths. Lowering common logN is a finite directional falsification, not an optimization. We froze geometry-only match specifications before outcomes; no model, circuit, candidate or fit used here. Official kit sram_metrics solves I_pg(VDD,vw)=I_pu(VDD,VDD−vw), and pFET ids is absolute voltage/current convention.

| Fixed logN dose | Broad disjoint n/p | Role-width disjoint n/p | Interpretation |
|--|--:|--:|--|
| −.2 | 7 / 11 | 2 / 3 | Both abstain (minimum 10 per polarity) |
| −.4 | 22 / 32 | 8 / 4 | Broad observed directional test only; role-width abstain |

All eight input-only cells have zero exact other-coordinate-controlled edges. Broad −.2 counts reproduce prior Task2 direction pair counts (reverse orientation). Broad −.4 eligible edges 24/36, legal rows 1184/1179. Role subsets n W 19–23 nm and p W 15–17 nm have legal rows467/242. No scoring of the abstained cells. Only broad −.4 labels read, 44 distinct n and64 distinct p frozen endpoints. Full-gate I-V exact kit grid complement; no interpolation.

| n Vd (V) | p complementary Vd (V) | Scaled median n−p log10 change (dec) | Unscaled median n−p difference (dec) | Min leave-one-pair difference (scaled dec) |
|--:|--:|--:|--:|--:|
| .092857 | .557143 | .017693 | .017756 | .015697 |
| .185714 | .464286 | .020150 | .020295 | .019966 |
| .278571 | .371429 | .021125 | .021243 | .021043 |
| .371429 | .278571 | .020817 | .021410 | .018610 |
| .464286 | .185714 | .025813 | .022096 | .023182 |
| .557143 | .092857 | .027236 | .023332 | .024786 |

Primary broad directional gate **4/4 central positive/stable**; all six complementary interior points also positive. Relative ratios of median changes around +4.2–6.5%, not observed circuit gain. Each polarity has generally lower current; central dose-normalized medians n −.00514 to −.00248 decades and p counterparts −.02830 to −.02408. Reported noisy series resistance (sum) rises med log10 n+.015861 (~3.72%), p+.036584 (~8.79%); exact log Ioff changes n −.05776/p−.19050. These associations are consistent with relatively weakened p drive but confounded; cross-polarity medians come from separately matched samples, with no exactly controlled pairs, and role-specific width support fails. No claim of actual PG/PU or write-root response, nonlinear variation, SRAM margin, yield or official score. Retain as broad mechanistic rationale only; **HOLD** actual role decision and preserve all gates. No further optimizer or promotion. Positive-dose and width-exchange failures remain intact.

Standalone source reads only authorized local kit data. The output is aggregate-only, with no row IDs, geometries, data-linked digests, weights, or per-row predictions; the two input-only computations must reproduce same support counts and matching geometry hash in memory before scoring.
