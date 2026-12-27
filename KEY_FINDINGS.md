# ASK2027 Track 1 — 핵심 발견 및 모델 최적화 기록
Updated 2026-12-25 KST, through R24. 이 문서는 실험 보고서의 복제본이 아니라 다음 모델 설계와 실험의 의사결정 입력이다. 원자료·코드·실험 조건은 각 링크에 보존한다. 
**역사적 선택(이전 라운드):** Task1 R11 물리+잔차 MLP, Task2/3/6 R4, Task4/5 R7 계열 5개 포트폴리오. 통합 파일 ASK2027_R11_OPTION_ONLY.zip (SHA256 74b106b8579951d96c03cde50ebd69f0296b5cfa3a2e44029f6c68c5d86f768b). 블라인드 정답·실제 실리콘 검증·공식 점수는 없다. R19 별도 부분 정합 대안은 Task2/3만 R11 기반으로 교체, 원본 6개 모두 보존. 현재 확인 가능한 별도 통합본은 offset_RBF 계열 임시본이며 공식 제출·최종 채택 아님(README 참고).
**증거 등급:** D = 공개 소자 데이터 held-out 개발 검증 (재사용 가능, 독립 확인 아님); P = 결정론적 모델 대리지표; M = 제공 회로 계산기+학습 모델 MC; A = 보존 데이터 사후 분석/수학적 계산; H = 후속 가설, 미검증. M은 실측·공식 점수와 다르다.

## 1. 소자 모델 (Task1, 2, 3, 6)
| ID | 사실 및 증거 | 모델 설계에 반영 | 상태 / 근거 |
|---|---|---|---|
| F01 | [D] 공개 I–V/C–V에서 7개 유효 aggregate로 곡선을 복원할 수 있지만 세부 저항/용량 분할은 식별되지 않음 | CP 7개 유효 좌표와 물리 forward evaluator 유지. 미식별 분할의 정확도를 주장하지 않음 | 채택; ROUND5_REPORT.md / task1_round5_identifiability |
| F02 | [D] R8 물리 carrier+cubic, R7 joint 경계 대비 G7 종합오차 약 58% 감소. 커널 약 51% 감소 | 알려진 형상 스케일을 forward에 보존하고 residual을 학습. 양수 log 변환과 Rs/Cside 합을 정확 구성 | 채택; ROUND8_REPORT.md |
| F03 | [D] R11 residual MLP, joint R8 .020341→.016881 (17.0% 감소); random 30.0%, Vth0 hold 15.2%, Tsp 11.9% 감소. 직접 곡선 NN·라티스 제약은 고정 gate 실패 | 8 원시+8 물리 특징, 32 tanh, 7개 residual. 도메인 지식은 정확한 관계만 강제하고 나머지는 학습 | 채택; ROUND11_REPORT.md / round11_neural_residual |
| F04 | [D] R13 p low-W .008555→.007910 R11 개선 7.54%. residual freeze 8.019× 악화, tangent +19.89%, 저차 물리회귀 +242%, width-affine MLP +3.28%. | 실제 W carrier 유지뿐 아니라 residual 폭 의존성도 유지. 경계 고정, 단순 접선, blanket monotonicity를 자동 적용하지 않음 | 네 대안 미채택; ROUND13_REPORT.md, round13_residual_projection/ATTRIBUTION.md |
| F05 | [A/D] p lower-W Vt0 residual secant −.656mV/nm, Cside −1.336 log-%/nm, Rs +2.002 log-%/nm; 공개 fitted CP 부분연관 방향도 일치. Vt0 freeze MAE .074→.622mV. K/Cint는 carrier로 상당 부분 설명 | K/Cint 물리 스케일 보존, Vt0/DIBL/n/Rs/Cside에 유연한 width residual. 조건부 연관이지 matched causal derivative 아님 | 원인 설명·후속 피처 후보; R13 attribution.csv |
| F06 | [D/A] W<15 실제 정답 없음. 990개 shape-only 검사는 전부 통과하나 정확도 미증명. p lower 90% Ioff interval cover81.2%, depth scaling95.1% (약 2× 폭), 같은 폭 상수95.5% | 외삽 거리와 교차 모델은 경고일 뿐. 실제 변동값 clip 금지. equality/positivity와 정확도 구분 | 채택된 안전 원칙; ROUND13_REPORT.md / round13_risk |
| F07 | [D/P] Task2 5모델 7 knob rank/sign 일치, R11–R8 최대 .0181%p. Tsh iso-leak root .500021V는 nominal 상한보다 미세하게 밖 | 단순 순위 변화가 불필요; 근 경계에 숨은 작은 차이를 clamp하지 않음 | 기존 Task2 유지; ROUND11_REPORT.md / round11_knob_transfer |
| F08 | [D] Task3 4-fold n/p R9 물리 9.559/9.010% MARE vs positive residual ML9.610/9.028%; Task6 R9 2.97% 개선이 10% gate 미달 | Pelgrom variance + geometry sensitivity 유지; 모델 복잡화/단조 강제만으로 개선 가정 금지 | 기존 유지; ROUND9_REPORT.md / round11_variation_model |

## 2. SRAM (Task5) — 왜 면적/쓰기 마진이 부딪히는가
| ID | 사실 및 증거 | 최적화에 반영 | 상태 / 근거 |
|---|---|---|---|
| F09 | [M] R6 2% 고마진 후보 WM6 15.85/15.70mV, Pany 96.93%; R7 2% 저외삽 후보 WM6 5.676/5.226mV, Pany79.13%. 2.5% 경계 후보 존재, 4% 후보는 half 실패; 5% 탐색 gate 실패 | 면적·마진·support 별 Pareto 포트폴리오. 외삽 적은 후보와 최고 점수 후보 모두 보존. 5% 절대 불가능 주장 금지 | ROUND6/7/14_REPORT.md 및 각 archive |
| F10 | [P/M] write-root vw variance는 PU 쪽 약79%, R9 PU 문턱 mismatch 약50% of vw variance. R10 vw 실제 모델 분산 15% 감소했으나 평균 WM 약8.2mV 감소, WM6 순 개선 불확실. | Var(vw) 단독 최소화 금지; 평균 WM 및 Var(vm),Var(vw) 함께 모델링. PU threshold/geometry sensitivity 특징을 보존 | 메커니즘; ROUND10_REPORT.md / round10_sensitivity |
| F11 | [P,A] M = nominal WM−6√(Var(vm)+Var(vw)) first-order independent proxy. R10 gate 106개 평균 gap loss 8.70/8.63mV > six-SD penalty 완화 6.99/7.42mV, 순 악화. Positive variances + exact M structure Ridge 예측오차18~19% 감소, 최적값 개선 미입증 | 출력은 mean 및 positive log variance로 분해하는 물리 구조 우선; 실제 objective M을 직접 비교. RP mean/variance tradeoff 유지 | R12 structured ridge 유용한 대조; ROUND12_REPORT.md |
| F12 | [M,A] 7개 기록에서 first-order WM6 proxy 오차 중앙값 3.152mV, 6/7 과대, 최고 +5.159mV. User gate 3mV pooled + halves; R14 8mV proxy guard는 경험적 완충이지 통계 보장 아님 | 수십 µV/mV 미만 proxy 개선만으로 새로운 MC/채택하지 않음. 모델별로 보고, 같은 random stream 결과를 독립 표본으로 세지 않음 | ROUND12_REPORT.md / round12_proxy_bias |
| F13 | [A] R9/R10 seed replay 76% any / 20% deep; 깊은 axis 주로 PU/PU2 width. 일부 좁은 PU 외삽에서 modeled WM이 좋아져 clip/삭제하면 평가 분포 편향 | Pany/E/deep를 risk 측정으로 사용하되 물리적 성능과 동일시하지 말 것. 독립 truth 없이는 offsupport correction 채택 금지 | round12_extrapolation_diag |
| F14 | [P] R12 직접 MLP top32 full hits 15 vs quadratic4, structured MLP8, random2; fresh broad geometry top32 all0. R14 AI support search 최고 1.816/1.758% (direct1.729/1.477); >2% worst margin6.006mV <8 | AI는 screening 가속기, 검색된 local 분포에 의존. 단순 Ridge/direct baseline 필수. 전역 우위나 실제 area 개선 인정하지 않음 | R12/R14 보존; no promotion |

## 3. 인버터 (Task4) — 가장 우선하는 최적화 병목
| ID | 사실 및 증거 | 최적화에 반영 | 상태 / 근거 |
|---|---|---|---|
| F15 | [M] 24 prior/reference design through R15; R6 A p99 delay worst6.646, G7 6.615ps; B7.005/6.980ps; R7 C7.136ps but Pany9.27%. 기존 Task4 포트폴리오 stress guard 5/5. R1/2 fastest raw candidates often fail stress. | best-of-five를 활용하되 fast/low-risk reserve 분리. 공식 reference와 raw hidden score unknown. 기존 안정 후보 먼저 보존 | ROUND14_REPORT.md / round14_portfolio |
| F16 | [A/M] 24 proxy-vs-stored-MC records: delay proxy +.036–.133ps median abs .0697; stress leak error −.6305 to +.2672 nA (섞임), R6/R7 subset overest. 1.5nA proxy rule 공식 raw3nA 아님 | 고정 proxy guard는 비교 기준일 뿐. 새로운 위험–점수 실험은 사전에 별도로 정의. 단순 일정 offset 보정 금지 | round14_proxy_bias |
| F17 | [P/M] R15 3840 archive/new rows, triple 565 gate rows, 16/16 kernel check; A/B 6.427/6.548ps & proxy stress 2.400/2.399nA. actual 4000 model draws: A 6.308ps and 7/1000 exceeded; B 6.506ps and15/1000. CP upper1.556%/2.612% >1%. | speed 양호해도 꼬리 risk fail은 reject. 네 모델의 p99 agreement는 안전 보장이 아님. 임계치 바로 밑 최적화 방지 | **2개 모두 탈락**, R11 유지; ROUND15_REPORT.md |
| F18 | [A/M] seed-inferred noise replay: A4/7, B11/15 exceedance가 기존 box 내부. Lg upper exit 490/272 rows with0 exceed. −2σ Lg + high Tsh 조건에 초과 집중: joint corner A4/5, B7/7 (cutoffs posthoc). | 방향성 위험 특징: signed Lg/Tsh, joint interaction, conditional leak sensitivity. 단순 unsigned Pany를 target risk로 사용하지 않음 | 후속 모델 설계 가설 H01. round15_tail_replay; 비인과·geometry raw 미보존 |
| F19 | [A/M] A G7 median leak +35.2%, relative extreme-tail stretch +39.8%; B median +55.5%, relative tail stretch +120.3%. MC p99 raw <3이 모두 성립해도 fixed stress CP fail. | 평균·p99 하나 말고 threshold exceedance와 high quantiles을 직접 예측. log-leak nonlinear shape features 필요 | round15_tail_risk |
| F20 | [P/M] 2차 log-leak Hessian quadratic-normal CDF: A physical p99 2.400→2.715 vs MC2.582, B physical2.399→2.734 vs MC3.758. B 여전히 26~27% 과소. n/p logsumexp mixture curvature approx65–80% Hessian trace | 단일 lognormal 대신 n/p 개별 off-current와 합산 구조, 고차/interaction tail approximation 검토. 2차 근사 자체만으로 인증하지 않음 | 후속 H02; round15_tail_curvature |
| F21 | [A] CP fixed α=.0125 n=1000 per model, upper<=1%면 k≤3. p=.003일 때 통과확률64.7%; p=.005 26.4%; .0075 5.85%. 90% per-cell power requires p≈.001746, 90% joint four-cell union bound p≈.001091. | 실제 risk 목표를 경계 1%에 맞추지 말고 높은 통과 power를 확보하는 수준(~0.1–0.2%) 연구. 추정 true p가 아니라 contract power | 수학적 설계원칙 채택; round15_shared/contract_power.json |

| F22 | [P/M,A] R16 unfitted component quadratic head: same inferred held noise row log MAE .0670/.0757→.00175/.00236 (~97%), A7/B15 exceed counts 정확 재현; p99 +1.96/+2.41%. Targeted nonlinear quadrature 0/5000 event mismatches. | n/p 분리 log-head와 정확한 logsumexp는 빠른 결정론적 surrogate로 활용. 단순 total quadratic/linear 및 동일 noise row 대조 유지. | 모델 내부 근사 개선, 안전 판정 채택 보류; ROUND16_REPORT.md / round16_components / round16_quadrature |
| F23 | [A,M] 같은 데이터의 integrated p B .77~.83%, observed1.5%, exact empirical 95% interval [.842%,2.462%]; paired fidelity와 population-risk estimation 차이. n=1000의 rate SE .264/.384pp, .25pp gate 보다 큼. | QMC mathematical head risk와 finite MC frequency를 분리하고 rare-event power·CI를 함께 보고. 특정 R15B 꼬리를 강제로 맞추는 학습 금지. | 모든 integrated gate 미통과; round16_statistical_audit |
| F24 | [D/P,A] R16 3 older geometries only (2 positives, R6 common seed). Ridge/MLP residual 모두 same-z 정확 count; MLP row MAE .00328/.00234 vs no-fit component quadratic .00175/.00236. 복잡 signed degree2 train .0022→held .1486. | 3개 설계만으로 고차 geometry 위험 보정 학습 불충분; no-fit physics component head를 강한 baseline으로 유지. signed feature는 활용하되 학습의 독자적 이득 입증 요구. | ML superiority 미입증, R11 유지; round16_neural_tail / round16_signed_tail |


| F25 | [P] R17 fixed 0.11% mathematical risk screen: 1,536 new charged deterministic proposals, 192 final G7 shortlist; 0 pass. Min A .3845% direct, B .2502% ET; independent recomputation exact counts. | near threshold risk optimization must not trade away confidence margin. Four-model/MC stage not reached; no change to R11. | R17 H03 screen failed; ROUND17_REPORT.md / round17_selection / round17_audit |
| F26 | [P,A] R17 best 5/class 2^18 fixed and 8 scrambled QMC repeats: min A .37842%, B .24986% (fixed); zero pass across 160 repetitions. Nominal leakage increase, not increasing estimated dispersion, drives observed fast-vs-slower proxy differences. | increasing QMC node count alone does not resolve current speed/risk tradeoff; separate nominal leak and variation, verify new hypothesis before expensive MC. | round17_qmc_stability / round17_tradeoff; conditional model diagnostic, not silicon truth |
| F27 | [P] R17 equal-budget DE/Ridge/ET best A all 1.9440nA; B 1.6631/1.6617/1.6468nA. Dedicated direct A1.9339/B1.6584 with 3x/class queries. | AI advantage must be risk-gate and cost comparable, not minor proxy improvement under differing budgets. Triage other task headroom before another logic search. | HOLD further near-cap search; round17_logic_ai / round17_logic_direct |


| F28 | [A,D/P] R18 six-task archival triage: Task1 99.111 illustrative dev index, Task3 frozen sample-SD MARE9.408 R9 9.285; Task6 four-surrogate mean regret envelope .006728%; Task4/5 currently constrained. Exact official score/weights unknown. | prioritize actual decision/score relevance and validated improvements, not model architecture complexity. No new candidate adoption. | ROUND18_REPORT.md / round18_task1_triage / round18_task3_triage / round18_task6_triage / round18_sram_triage |
| F29 | [A] official staged predictor reuse intent; frozen current option uses mixed models. Task2 R4↔R11 mean absolute .04084pp, ranks/signs unchanged; all frozen 5+5 circuit geometries already R11 deterministic cross-checked (not R11 MC). | establish canonical nominal model, document separate variant/uncertainty heads, verify consistent downstream path without rewriting or repeating MC. Exact single-artifact exclusivity unclear; clarify before actual submission. | R19 next priority; round18_score_audit / round18_task2_triage |

| F30 | [A,P] SRAM R18 archive: 8mV buffer at best supported ~2.56% area candidate requires +6.68–7.26mV nominal gap or −7.70–8.34% combined root variance (−13.42–14.49% vw alone) without nominal loss. R10 reduced vw ~15% but actual nominal WM lost ~8mV. | Next Task5 hypothesis must decouple mean and variance; no new pure variance optimizer or repeated MC. | HOLD; round18_sram_triage/required_headroom.csv |


| F31 | [P,A] R19 canonical R11 독립 matrix replay: 34 Task1 입력, CP 최대 상대오차8.81e−16, 기존 저장값8.70e−13, NPZ byte-identical, broadcast/positive/sum 검증. Task2 7-roots live replay delay max8.88e−16pp; R4↔R11 mean abs .04084pp, self-leak1.42e−7%, rank/sign7/7. | R11 nominal + equal-leak solver 정합; Tsh 21.21µV bound 초과 공개, clipping 금지. | 별도 Task2 대안 통과; round19_canonical / round19_task2 |
| F32 | [D] R19 8 clean folds 160 group-SD labels, nominal held exclusion. Pooled MARE9.284528→9.283597%, RMSE3.030123→3.030125mV; 모든 n/p ratio<=1.01 alignment gate. Full 40×4 CSV, same R11 nominal + positive area variance. | 명목 모델 통합 가능; 새로운 성능 이득 입증 아님. noisy finite-draw labels 및 auxiliary 한계 명시. | 별도 Task3 대안 통과; round19_task3 |
| F33 | [P,A] R19 same-geometry 10/10 circuit R11 deterministic replay diff<=2.06e−12; old screen logic2/5 SRAM5/5. Prior MC16 records, 12 raw recomputed, 4 summary; no R11 MC. | geometry와 older risk evidence 보존, proxy를 MC라고 해석하지 않음. | round19_circuits; original unchanged |
| F34 | [D/P] R19 WAC R11 anchor symmetric delay MARE1.172108% vs R8 1.172107%, combined1.207969%; 15/15 same-depth R8. Prior >=10% gain gate fails, guards pass. | R11+depth residual mathematically coherent but improvement unproven; independent paired-depth physical truth unavailable. | R4 유지. R19 partial option Task2/3 only, 6/6 schema pass; round19_task6 / round19_option |

| F35 | [D,A] R21 160 design groups×40 existing paired Vtsat/logIon, all negative correlation (median n−.894/p−.899). R19 rank-one physics held logIon SD MARE9.733/9.195 vs area18.393/17.940%; extra β proposed worsens covariance score .000244/.001580 nats (bootstrap CI crosses zero), 6/10 gates overall fail. | Keep simple physical threshold variance; coupled endpoint response supports mechanism not latent source or downstream yield. No added β. | round21_covariance / round21_audit; R21 prior art overlaps BPV, no novelty claim |
| F36 | [A] R21 paired covariance finite n40 SD relative SE ~11.3%, offdiag ~24% (normal benchmark); local vs global law distinct. Observed two-output covariance does not identify downstream g-variance outside rowspace J. | No joint-noise transfer into circuit without independent evidence. Use proper covariance metric as development diagnostic only. | round21_data_audit / round21_shared/IDENTIFIABILITY_NOTE.md / round21_physical_review |

| F37 | [A] R22 direct prior art: hybrid physics+NN (Eom 2025, Yang & Guo 2026), correlation BPV, risk-controlled optimization, WAC RC tradeoff all established. R5 four exact curve-null directions also invariant in provided nominal circuits at fixed totals. | Narrow falsifiable contribution: matched same-carrier 7 vs 11 CP residual representation under restricted label budget; R23 fixed plan. No automatic publication novelty. | ROUND22_REPORT.md / round22_contribution/device.md |
| F38 | [A] R22 binary prediction-powered risk control TPAMI2025 directly covers positive discrepancy CP bound; cheap probability requires certification, not point QMC. Other independent WAC/DTCO/latent-circuit truth absent. | Practical engineering application only if separate prospective utility gate; no repeat old MC or relaxed adoption threshold. | HOLD; round22_contribution/risk_design.md |

| F39 | [D] R23 matched 25%-label ablation four primary cells×5 controls: 0/20 gains ≥10%; 64/64 relative CP/tail guards pass, 36 repeated model-row n<1 violations (R7n). Full-budget agg7 best 3/4 descriptively; low-budget anchor errors dominate. | 7-coordinate sample efficiency not established. No data efficiency claim; stronger physics regression under scarce data, validate without clipping. | R23 FAIL/HOLD due two final exports incomplete but 16 blocks verified; round23_audit |
| F40 | [A] R23 installed sklearn1.8.0 multioutput mean-loss vs sum-data-gradient mismatch independently FD checked on synthetic 1/7/11 outputs (alpha1 relative gradient errors ~2e−10/3.807/5.400). All36 low-budget MLP fits abnormal termination. | Optimizer implementation confound, not proven cause. A future valid 7vs11 comparison requires exact objective/gradient alignment and matched loss weighting; do not tune or rerun R23. | round23_shared/optimizer_fd.json, INTERPRETATION_LIMITS.md |

| F41 | [D,A] R24 gradient-consistent solver synthetic FD <=1.5e−9, exact init; 31/36 corrected status0, 5 maxiter, no ABNORMAL vs old36. Held agg7 gains .0077–.4652%, all 4 fail5%, B 0/20 fail, 36 invalid persist. | Repair validity necessary; not prediction or sample efficiency gain, no candidate change. Mean objective effective shrinkage differs old gradient. | ROUND24_REPORT.md / round24_audit |
| F42 | [A,D] Read-only R23 low-sample anchor: R7 150/155 rows vs164 cubic features, rank149/154, held joint median regularized leverage~550/514 (full~3.08/2.61); errors 97.6×/44.3× full; 6 common anchor n<1 cases. | Low-label sparse polynomial extrapolation likely bottleneck; not causal proof. R25 data/domain first: analyze actual observed CP physical residual trends, not another optimizer. | round24_shared/ANCHOR_DIAGNOSIS.md |

| F43 | [D,A] R25 K only 1/11 CP, 4/44 gates. H2 vs H1 lnMAE −55.36–67.84%; H2/H3 .966–1.019. Effective per exponent ~1.005–1.010; Lg −.160 to −.151, Tsh .274–.287 across four reused dev cells. | Thickness-informed compact K law as candidate, not causal or nonlinear interaction. Test K-only held I–V against broad Ridge with identical other CPs. | round25_drive/REPORT.md, round25_audit/REPORT.md; HYPOTHESIS |
| F44 | [D,A] Rx/Cfr physically motivated features improve against weak H1 but fail strong broad H3 by 10–12× / 2.45–2.98×. No other CP passes. 86,164 held prediction rows and 176 block KKT checks reproduced. | Preserve negative controls; no new resistance/capacitance model or candidate. | ROUND25_REPORT.md; no inference to true silicon or hidden score |

| F45 | [D,A] R26 25% recovered K compact vs R8 joint K lnMAE −92.18%/−88.64%, but I–V error +5.02%/+1.73%; lower-edge K +.60%/+18.81%, I–V +15.44%/+4.93%. All four current gates fail, 42 inherited invalid appearances, 0 added. | Do not optimize individual CP accuracy in isolation. K-only substitution not adopted. Joint physical CP model with low-dimensional, stable carrier is a new hypothesis. | ROUND26_REPORT.md / round26_audit; 57,204 predictions independently verified, existing options retained. |

## 4. 다음 실험에 사용할 명시적 가설 (아직 검증 안 됨)
- **H01 (R16: signed point error 유리, integrated gate 실패):** signed Lg/Tsh와 joint tail을 파라미터화하면 Pany/1차 p99보다 stored model exceedance를 잘 예측한다. 과거 MC는 개발용 평가만; seed order inferred인 경우 표시. 단순 signed threshold/low-order regression 대조 먼저.
- **H02 (R16: same-z 유리, integrated gate 실패):** n/p 각각 log(Ioff)를 보정하고, 공통 형상 변동과 독립 Vt 변동을 반영한 합산 logsumexp 구조를 쓰면 단일 log-leak 1차/2차보다 tail probability 오차가 낮다. deterministic sparse quadrature/conditional integration 또는 ML residual은 비용 동등 비교. 새 평가 전 사전 지정 geometry split과 criterion; posthoc R15 결과만으로 선택 금지.
- **H03 (R17: 0/192 high-power screen passes; no MC):** tail-risk predictor가 실제 MC 계약의 통과 power를 향상할지 확인. 정확한 threshold P(stress*leak>3), predicted risk ~0.1–0.2%의 적절성 검토, 실제 MC acceptance는 변경 금지. R16의 비학습 component quadratic 및 targeted nonlinear head를 screening 후보로 테스트하되 true risk certificate로 취급하지 않음.
- **H04:** Task5 PU write-root mean/variance 구조와 constrained optimization을 실제 area 목표와 함께 쓸 경우 개선 가능한지 확인. 이미 실패한 단일 vw-min 또는 오차만 개선하는 소자 학습을 되풀이하지 않는다.

## 5. 진행 규칙 및 재현 포인트
1. 다음 round 시작 시 위 ID 중 직접 사용/반박하는 사실을 PLAN에 명시. 기존 기준과 분리된 새 가설, 사전 고정 기준, 직접법/가벼운 회귀 대비, 결과·비용·위험을 함께 보고. 결과 보고 gate 완화 금지.
2. 새 모델은 공개 held-out에서 검증하고, 실제 out-of-support 성능은 independent truth 없이는 **미확인**으로 둔다. "정확한 수치 형태"는 성능 보장이 아니다.
3. MC는 모델 검증이지 hidden truth 아님. 새 좌표에만 총≤2000 draws/geometry; 기존 입력으로 재실행하지 않는다. R15 rejected A/B 포함 latest logic exclusion = round15_audit/task4_exclusion_through_R15.csv (24 prior/ref, 1332 possible starter + historical serialized). SRAM 29 prior/ref +472 possible starter = round14_audit/task5_exclusion.csv. 각 새 실험 뒤 최신 목록을 확장하되 이전 파일 보존. 
4. 이번까지 한 실패: blanket monotonic lattice, direct curve NN, width freeze/tangent/low-order residual, tail interval equal-width disadvantage, full SLSQP timeout, 단일 vw variance objective, near-cap p99 speed search. 재시도는 다른 명시적 가설과 새로운 검증 조건이 있을 때만.
5. 신규 발견 추가 서식 (append):
   - ID / 날짜 / 실험 조건·증거등급 / 수치 / 비교군 / source path
   - MODEL IMPLICATION: 어느 입력/특징/수식/제약/목적함수에 반영할 것인지.
   - LIMITATION: 어디에서 검증되지 않았는지.
   - DECISION: ADOPT / REJECT / HOLD / HYPOTHESIS. 이전 상태와 충돌하면 수정 이유 기록.

## 6. H8b — 공식 6σ 기준과 실제 수율 (2026-12-26)
- 조건·증거등급: 제공 곡선에서 찾은 소자 식 + 공식 변동 표와 회로식. 모델 안의 검증이며 실측 수율이 아님. [원문](research/DOT_LIMIT_AND_REAL_YIELD_2026_12_26.md)
- 수치: 평균 − 6σ ≥ 0을 만족하는 셀의 쓰기 실패율 1.1e-5(실제 4.2σ). 3천만 번 직접 계수와 2,000회 중요도 표본추출이 17개 구간에서 일치. 같은 면적의 실제 실패율 최적은 39분의 1.
- MODEL IMPLICATION: 수율을 말할 때는 평균과 표준편차가 아니라 가장 실패하기 쉬운 점까지의 거리와 중요도 표본추출을 쓴다. 채점용 후보는 공식 기준, 권장 셀은 실제 실패율 기준으로 나눠 고른다.
- LIMITATION: 1e-9 근처는 직접 셀 수 없어 변동을 키운 조건에서 방법만 확인. 다이 내 변동만 포함.
- DECISION: ADOPT (해석 보고서), 제출 2–5번 칸은 유지.

## 7. H9 — 2,000회 안에서 확인한 꼬리와 기준의 맹점 (2026-12-27)
- 조건·증거등급: 6절과 같은 모델 안의 검증. 셀마다 모든 회로 계산을 합쳐 2,000회 이하. [원문](research/DOT_TAIL_WITHIN_BUDGET_2026_12_27.md)
- 수치: 셀 123,156개. 합격선 주변에서 예측 실패율 1e-5대인 셀은 센 실패 989, 예측 990.8, 평균과 σ로 계산하면 8.2. 과소평가는 설계 공간 전체 1.1–2.8배, 합격선 주변 100–840배.
- MODEL IMPLICATION: 평균 − 6σ를 목적함수나 제약으로 최적화하면 그 기준이 실패를 가장 못 보는 셀로 간다. 최종 후보는 실패율로 따로 확인한다. 꼬리 검증은 한 셀을 오래 세지 말고 많은 셀을 짧게 세어 묶는다.
- LIMITATION: 1e-7대는 센 실패가 8번뿐이다. H6–H8의 일부 설계는 과거에 한도를 넘겨 계산했다. 6절의 3천만 번 직접 세기는 근거로 쓰지 않고 이 절로 대신한다.
- DECISION: ADOPT (해석 보고서 3번 항목, 칸 간격).

## 8. H7–H9 독립 감사 후 현재 결정 (2026-12-27)
- [H8 감사](research/dot_followup_20261226/h8_independent_tail_rule_audit/REPORT.md) / [H9 감사](research/dot_followup_20261227/h9_public_count_audit/REPORT.md). H9 두 주요 인근 구간의 집계 직접/Gaussian 건수비 102–121은 재계산 확인; 실제 통과 셀만의 현상, 개별 위험 순위, 인과기전, 840배 및 1e-9 보장은 미확인. 위 6–7절은 원 보고의 역사적 기록이다.
- MODEL IMPLICATION: 공식 제약과 모형 조건부 꼬리 위험을 분리 표시한다. 기존 캐시의 통과/불통과 분리 및 가중치·분모·선정 과정 점검이 선행되어야 한다.
- LIMITATION: 과거 초과 이력은 삭제되지 않으며 H9 실행 내 한도 주장으로 누적 준수를 확인할 수 없다. 정확 원본·실행 장부·공식 평가기 미확인.
- DECISION: 기존 H9의 ADOPT는 모형 내부 관찰에 한정. 제출 후보/새 간격 및 실제 점수 개선은 HOLD. 신규 MC 대신 기존 증거 감사 우선.

## 9. H10–H11 — 합격의 실제 뜻과 재는 위치 (2026-12-27)
- 조건·증거등급: M. 새 셀만 사용, 셀마다 모든 회로 계산 합계 2,000회 이하, 합격 판정과 실패 세기의 난수 분리. [원문](research/DOT_PASS_LEVEL_AND_BIT_LINE_MARGIN_2026_12_27.md)
- 수치: 합격 셀 102,032개에서 실패 698번(예측 680.7, 정규분포 계산 0.025). 실제 수준과의 상관은 공식 여유의 평균/σ 0.26, 비트라인 여유의 평균/σ 0.99. 독립 감사 도구에서도 합격 셀 48,199개의 쓰기 실패 245번을 255.1번으로 예측했고, 28개 묶음 모두 구간 안이다.
- MODEL IMPLICATION: 7절의 "최적화하면 기준이 실패를 가장 못 보는 셀로 간다"는 틀렸다. 무작위 합격 셀도 같다. 꼬리를 평균과 σ로 다룰 때는 문턱전압에 직선으로 반응하는 양(비트라인 전압)으로 잰다. 최적화 제약에는 공식 기준과 비트라인 기준을 함께 넣는다.
- LIMITATION: 모형 안의 결과이며 실측 수율이 아니다. 비트라인에서도 정규분포로 계산한 실패 수는 실제의 3분의 1이라 치우침 보정(+0.3σ)이나 중요도 표본추출이 필요하다. H6–H8의 과거 한도 초과는 남아 있다.
- DECISION: ADOPT (해석 보고서 3번 항목). 제출 후보는 공식 채점 방식에 맞춘 그대로 두고 채택 여부는 연구자가 정한다.
