# R17 — high-power tail screening (development, 2026-12-25)
## Fixed question and result
Can new faster Task4 designs pass a high-power screening target without changing the R15 confidence contract? The R17 plan and exact selection rule were saved before outcome inspection and pushed (`53432dd0fa9e4ad60e614b2de20f302cebef819a`). R15 and R16 failed gates CIs unchanged. **STOP this round; no nominee, no new MC, no portfolio promotion.** This is finite-pool evidence, not a proof of infeasibility. True silicon and blind scores unknown.

## Search and screen
- New direct 768 distinct geometry rows, 384/class. New AI/direct-DE comparison 768 charged rows (635 distinct overall, shared initial queries), 128/arm/class, A/B 123/171 gate rows vs dedicated direct A/B 156/169; comparison of DE, Ridge and ExtraTrees within that experiment equal budget, not across dedicated direct/other arms. No overlap between new direct and AI or exclusion history; 1396 exclusion rows, incl 24 prior MC/reference. Archive 3840 rows, 238/325 triple gate rows after all filters.
- Best speed-feasible first-order stressed p99 in direct: A 1.933902nA at 6.598734ps, B 1.658361nA at 6.848651ps. Same-budget DE/Ridge/ET A all 1.944016nA; B 1.663135/1.661730/1.646826nA (ET ~0.98% better than DE). These are proposal proxies only. Direct 0/156 A, 0/169 B with worst first-order p<=.0011.
- Fixed 192 unique shortlisted (96/class, 32/source/class); G7 quadratic on 14,016 deterministic n/p stencil locations (73 per row); 65,536 standard-normal mathematical Sobol nodes per row, not kit MC. R8 implementation validated separately on archived inputs but no R17 new candidate was evaluated by R8 since G7 gate is empty.

| Class | archive min p | direct min p | AI min p | threshold | passes |
|---|---:|---:|---:|---:|---:|
| A | .4028% | .3845% | .3922% | .11% | 0/96 |
| B | .2808% | .2640% | .2502% | .11% | 0/96 |

Best A direct quadratic p99 2.187730nA; B ET 1.896041nA. Independent audit exact pool order and coordinates, p counts 252 and 164 / 65536 (>72 max); independently recomputed minima using 146 deterministic locations. R8 candidate list empty. Exact error control requires CP upper <=1% at alpha=.0125, n=1000, k<=3; if true modeled p=.0011, per-cell power 97.4335%, arbitrary-dependence four-cell lower bound 89.734% (exact >=90% target .001090908); independence not asserted. If true p equaled the best head estimate, single-cell acceptance would only be ~46.4% and ~75.7% respectively. Not a calibrated estimate of actual probability.

## Numerical and physical diagnostics
- G7 independent implementation R16 5 designs: f0/g exact, Hessian max diff 5.55e-14, p exact, p99 max diff 3.64e-14. R8 independent on archived R15 physical rows: log MAE .003119/.003603, known same-z event counts 7/15 exact; mathematical probabilities .7263/.7507%, not matching finite sample B1.5%. No actual MC. The model fidelity distinction remains.
- Top5 each class: fixed Sobol 2^18 A min .37842%, B .24986%; 8 scrambled diagnostic repetitions at each size, none <=.11% (160 new mathematical integrations, 730 deterministic locations). No evidence numerical integration resolution caused zero G7 passes in these top candidates. This does not certify model correctness.
- Direct proxy decomposition: across observed fast vs slower samples, increase mean log stressed q99 A .356–.359/B .408–.410 driven by mean log nominal leakage increases A .364–.371/B .421–.424; log spread contribution slightly negative. Vth0 nearby +10mV associated with ~+.258/.261ps delay and ~-.325/-.322 log stress. Observational model diagnostic, not causal or actual silicon. Focus on nominal-vs-variance decomposition instead of simply fitting larger residual head. 
- Archive scenario σ from 5 older cases .8014–.9197 means target first-order p<=.0011 would need q99 ≤1.664–1.525nA; min archive G7 q99 for speed/support A1.8803 and B1.6607. No global proof. This separates high-power goal from original official p99 rule.

## Decision
No geometry passed; do not change speed/support or risk after seeing outputs, do not consume 2000 MC budgets for rejected proposals. R11 OPTION unchanged; original six outputs remain. A more complex optimizer alone did not produce enough headroom. R18 triage should compare other tasks' actual score leverage and focus only on a justified next hypothesis. 

## Artifacts
Local `round17_shared`, `round17_selection`, `round17_logic_direct`, `round17_logic_ai`, `round17_g7_screen`, `round17_r8_screen`, `round17_archive_analysis`, `round17_audit`, `round17_qmc_stability`, `round17_tradeoff`. Direct initial metadata erroneously referenced R15 plan SHA, corrected provenance only; numerical outputs unchanged. All experiments on development model/calculator; raw proposal coordinates and arrays excluded from public history.
