# Illustrative uniform leakage-shift sensitivity — frozen eleven rows

No independent population reference was observed. The organizer's documented 3 nA is the empirical p99 tuned on a hidden scoring sample, while the approximately 2.645 nA comes from a model-conditional reference integration. Their ratio is **not** an estimated transferable calibration or quantified model bias. As one predetermined hypothetical scenario, apply a uniform multiplicative factor 3/2.645 = 1.1342155 to the predicted average inverter leakage. This is exactly equivalent to testing the unmodified model at the reduced diagnostic cap 2.645 nA, still with probability cutoff 1%. The raw cap remains 3 nA and all prior internal stressed criteria (2.222... nA, probability 0.001090908), class speed/support guards, geometry, work-function setting and q1024/q4096 node sets remain unchanged.

Identical immutable six bases and five earlier proposals were reconstructed from prior locked source and checked against old summaries. All prior aggregate raw/stressed risk fingerprints and counts matched; no actual MC, new designs, model search or candidate replacement. All risk values below are deterministic participant-model conditional integration outputs.

| fixed panel | nodes | raw 3 nA mean risk | diagnostic 2.645 nA mean risk | raw joint pass → diagnostic joint pass | old stressed joint pass |
|---|---|---:|---:|---:|---:|
| 6 bases | q1024 | 1.05363% | 1.49223% | 1/6 → 1/6 | 0/6 |
| 6 bases | q4096 | 1.14154% | 1.55749% | 1/6 → 1/6 | 0/6 |
| 5 proposals | q1024 | 0.64460% | 0.95479% | 5/5 → 1/5 | 0/5 |
| 5 proposals | q4096 | 0.74856% | 1.03902% | 5/5 → 1/5 | 0/5 |

Both-resolution intersection counts likewise 1/6 → 1/6 and 5/5 → 1/5. This is a targeted fragility diagnostic: four of five proposal raw passes are lost under this illustrative uniform leakage-inflation scenario, but the same rows never passed the stronger previously locked stress guard. It does not select the surviving proposal, show transferable bias, identify real 1% safety, or validate any official score. The actual relationship of reference and candidate errors is unknown; one empirical scoring anchor cannot identify it.

Reproduction requires the authorized starterkit, prior full local frozen aggregates (offset_proposal_q4096/aggregate.json and vt_offset_transfer/six_aggregate.json), existing five reconstruction sources/full prerequisite aggregates, and the private frozen point file. Execute python reference_alignment/reference_alignment.py from the established study directory, which regenerates only this aggregate. Replay prints private prefix diagnostics in a local run log; **do not publish logs, coordinates, private points, weights, or row-level predictions**. Public candidate-safe output is only LOCK.md, reference_alignment.py, aggregate-only aggregate.json, replay check and this report. No original artifact overwritten, no candidate adoption or push.
