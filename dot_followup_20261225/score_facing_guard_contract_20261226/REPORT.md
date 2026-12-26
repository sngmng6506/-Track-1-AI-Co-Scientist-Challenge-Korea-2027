# Task4·Task5 score-facing contract / 채점과 내부 검증의 구분 (2026-12-26)

**Scope.** 규칙 해석과 가상 오차 산술만 정리한 메모다. New experiments, candidate selection/adoption, threshold changes, external evaluator calls: none. The organizer's final evaluation remains unavailable; supplied-model outcomes are diagnostic proxies, not official points.

## 1. Official scoring contract / 공식 채점

Source: participant starterkit `README.md` §§1, 6 and `data/spec.json` (`specs.logic`, `specs.sram`), distributed through the [official competition data page](https://aifactory.space/ko/competitions/9332/data) and [Track1 notice](https://aifactory.space/ko/competitions/9332/posts/notice/271). The organizer states that its answer-generating simulator is not disclosed. Participants use the supplied simulation data; official re-evaluation, not the predicted submission columns, determines Task4/5 scores.

| Contract | Task4 (3-①, INV FO3) | Task5 (4-①, 6T SRAM) |
|---|---|---|
| Submission | 5 legal designs; 7 shared knobs + Wn, Wp | 5 legal designs; 7 shared knobs + W_PU, W_PD, W_PG |
| Hidden evaluator constraint | Leakage empirical p99 ≤ 3 nA | Read AND write margin mean−6SD ≥ 0; median read current ≥ 30 µA |
| Objective | Minimize 99th-percentile FO3 delay | Minimize cell area |
| Score endpoints | 0% reference-relative delay improvement → 0; 25% → 100 | 0% reference-relative area reduction → 0; 5% → 100 |
| Candidate choice | Highest-scoring of five; spec violation scores zero | Same |

The hidden evaluation seed is fixed but not revealed; the official kit explicitly warns that near-boundary candidates can fail. Both objectives specify 2,000-run MC in `spec.json`, and common setup caps MC at 2,000 per design. The reference logic leakage is tuned to 3 nA under the **organizer's fixed MC**, not an independently known population quantile. Score endpoints alone do not establish an intermediate linear curve, clipping or total-ranking weight. Thus neither a local 16% delay improvement nor a 1.25% area saving gives a known numeric official score. In particular 0% area saving is the explicit zero-point endpoint even when feasible.

Shared nominal constraints: W per transistor 15–25 nm, CPP 45 nm, supply 0.65 V, three sheets; Lg 12–16 nm, Tsh 5–7 nm, Tis 3–7 nm, Tsp 5–9 nm, ksp 4–7, logN 19.7–20.7, Vth0 0.25–0.50 V. Contact length `45−Lg−2 Tsp−2` must be ≥10 nm. SRAM area uses `2 CPP [2 max(W_PD,W_PG)+2 W_PU+3(28 nm)]`. No extra generated training/validation labels, changed MC law, unauthorized scorer, or altered spec is implied.

## 2. Model diagnostics, preferred assumptions, and old engineering admission / 내부 지표 분리

- **Raw official-aligned model diagnostic:** apply the stated raw constraints and objective using the supplied learned circuit model, separate from actual organizer evaluation. Report deterministic legality, raw empirical quantiles/margins/current, and model-relative improvement. Raw model pass is not an official pass.
- **Preferred nominal / scenario diagnostics:** Task4 compare both fixed nominal predictors and fresh prelocked model tapes. Report raw p99 at 3 nA and the fixed reference-discrepancy scenario 2.645 nA; also explicitly labeled hypothetical multiplicative leakage scenarios below. These are neither calibrated corrections nor substitute official limits. Task5 use the residual-plus-geometry AVT point fit (held grouped Vtsat SD MARE ~9.30%, vs naive-total-plus-geometry ~16.60%) and separate adverse marginal-p95 AVT sensitivity mode. These preferred modes are supported for marginal device SD under the modeled law, not validation of nonlinear SRAM tails; paired marginal p95s are not simultaneous 95% bounds. Preserve legacy naive-total-plus-geometry mode and all failures. Larger AVT is not a proven one-sided adverse bound on every nonlinear margin/current.
- **Old internal engineering guard unchanged:** Task4 original raw exceedance ≤1%, stress cap `3/1.35 nA` with modeled risk limit 0.1090908%, class-specific 6.60/6.85 ps FD speed, original support/validity checks; keep stress/speed/support as separate stricter joint admission. Task5 retain original all-mode/all-seed, support, RM6/WM6 ≥8 mV, median Iread ≥31 µA, and ≥2.5% area improvement criteria. These are engineering policy, not organizer scoring rules, and this note does not relax any criterion. A failure can still be a score-facing investigation lead; it does not become an adopted design. Conversely an official-aligned raw model pass alone does not establish robustness or score.

## 3. 13%/8% hypothetical inflation / 오차 해석별 산술

Let `p` denote a modeled leakage p99 in nA. The claim that 2.3–2.4 nA remains under 3 nA has two different interpretations. Treating both percentages as multiplicative increases of the predicted quantity gives `b=1.13×1.08=1.2204`. If both mean estimates are 13% and 8% below their respective true quantities, the inverse factor is `b=1/(0.87×0.92)=1.249375312...`. The mixed convention 13% lower than truth, followed by 8% inflation relative to model, gives `b=1.08/0.87=1.24137931...`.

| Hypothetical factor | Safety target 3/b (nA) | 2.3×b | 2.4×b | 2.55×b |
|---|---:|---:|---:|---:|
| 1.13×1.08 | 2.458210 | 2.806920 | 2.928960 | 3.112020 |
| 1/(.87×.92) | 2.401200 | 2.873563 | 2.998501 | 3.185907 |
| 1.08/.87 (mixed) | 2.416667 | 2.855172 | 2.979310 | 3.165517 |

With the stricter convention, 2.4 leaves only about 0.00150 nA of hypothetical slack; 2.55 exceeds 3 nA in all these hypothetical scenarios. The fixed five nominal target values 2.05, 2.20, 2.30, 2.40 and 2.55 nA may form a predeclared exploratory headroom ladder, not five new official specs. The 2.55 arm is deliberately aggressive; the 2.05 arm provides modeled headroom, not a guaranteed backup.

**Crucial limit:** if every matched process realization actually obeyed `L_true ≤ b L_model`, then the true exceedance of 3 nA would be at most the model exceedance of `3/b`, plus any probability on which this inequality fails. Neither a uniform factor nor its failure probability is established. An average bias or a reference p99 ratio cannot give this bound. A reference-model p99 around 2.645 nA versus the organizer's known 3 nA reference scalar provides an illustrative factor around 1.134, not a calibrated transferable upper bound. Seed error is random, not a proven ±8% bound; fresh surrogate tapes provide sampling sensitivity under fixed model assumptions, not independent physical validation. These scenario calculations also do not correct delay or account for dependence. Avoid presenting portfolio arms as independent chances or choosing a favored seed/model after observing outcomes.

**Decision:** retain both tracks in reports: (a) official-aligned raw model objective/spec indicators, and (b) preferred/scenario diagnostics plus existing engineering admission. Anything promising but failing old admission remains an explicitly non-adopted validation lead. Only the hidden evaluator or authorized independent matched data can test actual spec/score; no numerical official score, actual safety, or changed design decision is asserted here.
