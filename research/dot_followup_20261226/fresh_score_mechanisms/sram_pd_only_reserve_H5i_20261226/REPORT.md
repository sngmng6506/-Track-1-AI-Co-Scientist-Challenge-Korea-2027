# H5i — one fixed equal-area pull-down reduction on frozen score-facing reserve (2026-12-26)

**Decision: HOLD_STOP.** Two same-tape joint raw candidate memberships improved under the preferred models while four-tape coverage stayed unchanged, but the prelocked common margin-loss ceiling increment missed the +2mV requirement. No confirmation/retuning/extra candidates, adoption or submission. The older strict gate remains unchanged, and all modeled area savings <2.5%. No physical or official score claims.

Prior H5h preferred marginal minima across the five reserve rows identify WM6 as limiting; RM6 min ≥41.899mV, median Iread min ≈39.226µA. The PG-only footprint allowed PD width reduction without changing max(PD,PG). A weaker pull-down may raise the opposite-inverter trip point vm; the supplied write node vw depends on PG and PU, not either pull-down (and the paired tapes preserve those device inputs). Thus test the read-current/read-margin headroom exchange with one fixed **PD and paired PD2 −1nm**, not the earlier PG-only widening. Earlier PD-only 480-cell investigation was nominal/FD on different 32 geometries at 2.5–5% area reduction, not this fixed low-saving reserve nonlinear diagnostic. No novelty-in-literature or physical causal finding claim.

## Locked method
All five existing H5h reserve rows, one design intervention on each; no postoutcome selection. 5/5 static legality, exact same area, and q90 nearest-neighbor support of all role-width inputs passed. Unchanged offset_RBF frozen checkpoint and AVT modes (corrected geometry residual + marginal p95 primary; naive-area separate stress). Reused four exact H5h seed tapes, each 2,000 model draws, 60 new helper calls = 120,000 modeled memberships, all valid and finite. The prior H5h 84 archived records remain unchanged; all 60 corresponding tape digests, component identities, and output ordering checked. No new random bank, labels, model fit, or independent scorer. Exact unrounded geometry and old area rule retained; no clipping or hidden evaluation.

Primary raw: RM6/WM6 ≥0 mV, median read current≥30µA jointly in both preferred modes on the same tape. Previous 2.5%-minimum-area and strict 8mV/8mV/31µA and all3 mode qualification remain separate, unchanged. Locked PASS required (i) all static criteria; (ii) no prior joint raw passing member/tape lost; (iii) both-mode any-member four-of-four tape coverage retained; (iv) common margin-loss ceiling increment ≥2mV. Ceiling = min_t max_{c:I_{ct}>=30} min(RM6_{ct},WM6_{ct}), with each metric minimized across the two preferred modes, as previously defined. Pure hypothetical summary-shift slack, not measured error bound or physical yield.

| Existing paired tape diagnostic | Frozen reserve old | One-shot PD-only −1nm |
|---|---:|---:|
| Primary joint raw counts per tape | 2,5,4,2 | 4,5,4,2 |
| Any preferred joint raw/4 tapes | 4 | 4 |
| Fixed rows passing all 8 preferred memberships | 2 | 2 |
| Best-area saving by tape (%) | 1.50,1.75,1.75,1.50 | 1.75,1.75,1.75,1.50 |
| Common margin-loss ceiling (mV), with min Iread 30/31/32µA | 7.005813 | 7.570561 |
| Raw all12 cells | 0 | 0 |
| Strict all12 circuit / old full guard | 0 / 0 | 0 / 0 |

Two gained preferred joint raw memberships, zero lost. However margin-loss ceiling increased **only +0.564748 mV** (<+2mV), and worst tape's area saving (1.5%) unchanged. Preferred mean paired metric change:

| AVT | RM6 (mV) | WM6 (mV) | Iread (µA) | Raw passing memberships old → new |
|---|---:|---:|---:|---:|
| naive kit area | −3.7903 | +0.3997 | −0.8839 | 0→0 |
| geometry residual | −3.4826 | +0.5078 | −0.8710 | 20→20 |
| upper marginal p95 | −3.5455 | +0.4847 | −0.8760 | 13→15 |

The intended writeability effect has positive modeled sign on all 60 comparisons, but consumes disproportionate read margin and gives too little improvement. Hypothesis rejected *under this fixed protocol*. No additional width dose or new bank. This is a useful model-relative negative design result, not a global SRAM infeasibility statement. Hidden actual evaluator, true process tails and official score remain unknown.

## Replay and verification
Run audit.py in the authorized workspace after prior data/source/checkpoint locks exist. The first run's private design-binding and records were created and retained locally; public scripts/aggregate expose no candidate coordinates, data, weights, candidate/seed-specific digests or raw samples. verify.py independently recounts archived H5h and new indexed records, both-mode membership decisions, mean metric deltas, all12 counts, and common margin slack by scalar loops; all assertions pass. verification_safe.json reports aggregate receipts only. No new model calls in the verification. Source and prospective LOCK are retained, no push by agent.
