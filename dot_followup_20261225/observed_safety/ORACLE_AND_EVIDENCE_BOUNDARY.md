# ASK 2027 Track 1: supplied evidence versus hidden evaluator
Starterkit README identifies supplied observations as committee-generated synthetic physics-simulator outputs at IRDS 2025, not measured silicon or distributed TCAD. The hidden answer generator is not shipped; participant compact formulas and sampling helpers require a learned mapping from geometry/variation to compact parameters.

| Stage | Supplied observations | Available computation | Not independently validated by kit |
|---|---|---|---|
| Task1 | 1,200 n + 1,200 p nominal rows; 8 geometries, 11 CP outputs (synthetic extraction noise 1–2%), Vtlin/Vtsat/SS/Ion/Ioff, 58 curves | ids/idvg/idvd/cvg from predicted or supplied CP | hidden 600 inputs, real measurements |
| Task2 | seven perturbations, reference geometry; no circuit labels | logic_metrics and own reference iso-leak root | true reference leakage, hidden delay-change table |
| Task3 | 80 groups/polarity ×40 Vtsat/log10_Ion draws; no realized perturbation coordinates | local_var, learned devfn, extract | Ioff/Cgg/full CP variation and joint circuit tail |
| Task4 | specified reference p99 leakage tuned to 3 nA; no MC panel or delay observations | logic_mc with shared n/p geometry and separate dVt; cap 2000 per call | true joint leakage and delay, independent p99 safety |
| Task5 | no observed circuit samples | sram_mc (5 independent local transistors), sram_metrics (explicit proxies), area formula | true margins or Iread safety |
| Task6 | 800 n + 800 p rows with geometry, wac, CP, Ion/Ioff | depth surrogate and logic_metrics | actual optimal WAC/FO3 in 15 supplied cases |

All six submission templates are header-only; public baseline-score summary is not a queryable scoring oracle. Tasks4–6 are recalculated by the hidden simulator, predicted columns are not scored. Exact cross-polarity matches on the seven common process coordinates (allowing different n/p widths, requiring matched WAC where applicable) give zero pairs for nominal, MC groups, and WAC rows. Hypothetical composition of different observed CPs remains a participant-model result. Neither 40-draw Vtsat/logIon groups nor single reference p99 description identifies joint circuit leakage/variation or SRAM safety. Deterministic area/contact formulas enforce problem-definition geometry, not electrical performance.

**Decision:** no independent circuit safety calibration is possible from these supplied files. Require fixed previously unobserved high-fidelity committee/simulator outcomes for certification, or explicit HOLD. Do not reinterpret repeated surrogate Monte Carlo as true evaluator outcomes.

Source locators: starterkit README lines 5, 44–49, 68, 92, 104, 135–149; mbcfet_kit/compact.py lines 1–6, 99–113, 124–137; mbcfet_kit/variation.py lines 17–43; data/spec.json reference_logic. No dataset rows, candidate coordinates or raw outputs included.
