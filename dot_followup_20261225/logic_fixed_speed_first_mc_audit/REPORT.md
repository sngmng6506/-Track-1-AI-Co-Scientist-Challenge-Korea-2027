# Independent audit of five frozen speed-first nonlinear helper comparisons

Read stored private per-call summary metrics only; did not rerun candidate reconstruction, fitted models or circuit calculations. Verified root input-lock hashes, root source and lock SHA, and the archived order of classes/speed caps (2 class A, 3 B) independently using both latent_proposal_q4096/q4096_aggregate.json and latent_proposal_transfer/proposal_transfer_aggregate.json. The latter contains prior all-five support-pass fingerprints and both have the same exact original proposal-transfer sequence used by root reconstruct(). This verifies the class/order contract from archived records, not an independent original geometry replay.

Across 40 candidate calls (80,000 modeled draws), 8 reference records and 2 models×4 seeds×5 fixed cells, all stored CP validity counts are 2,000 per polarity; finite positive recorded quantiles, process/box diagnostic counts within support and threshold counts nested correctly. Four distinct seed fingerprints, exact same tape per seed across models/candidates/references. Reference recorded p99 leakage/delay, raw count and device validity exactly match prior reference archive (max quantitative discrepancy 0). Root summary's 101 numeric fields independently recompute exactly, maximum error zero, including every raw and speed count and paired relative comparison.

| Joint statistic, both models | Seedwise counts |
|---|---|
| Raw p99 ≤3nA | 3,1,4,5 |
| Raw p99 and original class delay-cap | 2,1,4,4 |
| Empirical stress count ≤2 and delay-cap | 0,0,0,0 |
| Supplemental p99 ≤2.645nA and delay-cap | 1,1,1,3 |

Across all seeds and both models, exactly **one same fixed cell** meets raw leakage and speed together. Its minimum paired delay reduction relative to same-seed own-model reference is **16.2661485%**. Retrospective per-seed selecting the best jointly raw+speed-feasible result yields min over seeds 16.7141974%, but cannot be equated to the single fixed design. The stress threshold is 0.001090908 ×2000, hence counts ≤2; no raw+speed or other cell satisfies all stress cases; historical conditional QMC stress guard remains zero passes. For supplemental 2.645nA nominal scenario, p99-quantile gate and exceedance-count≤20 empirical diagnostic happen to give identical counts in this experiment (both model seedwise pass 1,1,1,4; together with speed 1,1,1,3; all four/both model speed+scenario 1/5). Their equality is a stored-data coincidence, not a general interpolation identity. The supplemental scenario is not a calibration or safety certificate.

Prior conservative 16 all-model/all-seed raw pass count=16 and raw+speed=0 also reconciled to earlier public aggregate. These stored sample metrics verify arithmetic and provenance only; raw sample vectors not used, so the actual empirical quantile computation itself is not independently reconstructed. No independent physical evaluation, official score, claim of verified SRAM/logic safety or candidate adoption. Export audit source, aggregate and report only, no per-cell outputs or identities. No push.
