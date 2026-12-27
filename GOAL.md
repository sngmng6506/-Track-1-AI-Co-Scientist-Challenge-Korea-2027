# 연구 목표
ASK 2027 Track 1 반도체 지정 과제에 대해 정확한 물리 제약 기반 소자 예측과 위험을 고려한 AI 설계 최적화를 수행한다.
## 우선순위 (2026-12-25)
대회에서 실제로 더 좋은 설계를 찾고, 공식 요구 성능·제약과 연결되는 개발 검증을 최우선으로 한다. 수학적 증명은 파라미터·평가기·위험 판정의 신뢰성을 설명하는 보조 결과이며 그 자체를 연구의 목적으로 삼지 않는다. 평균 예측오차만 줄어도 설계 선택 또는 사양 만족 개선이 없다면 모델을 채택하지 않는다. 실제 블라인드 점수·실측은 모델/계산기의 개발 결과와 분리한다.
## 질문
공개 소자 데이터에서 검증된 물리+잔차 학습 모델을 활용해 정확성을 유지하고, 변동성에 강건한 회로 설계를 더 효율적으로 탐색할 수 있는가?
## 원칙
- 고정된 공개 개발 분할·모델·지표·통과 기준을 실행 전에 기록한다. 변경은 별도 가설/회차로 구분한다.
- 정확한 물리식을 보존하고 미지의 관계에만 학습을 사용한다. 사람이 임의로 범위 밖의 입력을 잘라내지 않는다.
- 단순 비교군, 실제 비용, 실패 및 부정 결과를 기록한다. 후보의 점수·안전성·불확실성을 별도로 평가한다.
- 모델 대리평가, 제공 계산기+학습 모델 MC, 실제 물리 관측, 공식 블라인드 평가는 구분한다.
- 반복 가능한 기존 모델 평가를 활용하며 과거 MC를 무작정 반복하지 않는다. 새 후보 MC는 사전에 고정된 예산과 후보 잠금을 적용한다.
- 공개 저장소에는 대회 제공 데이터 원본, 제출 후보 좌표와 CSV, 원시 MC 배열, 모델 아티팩트를 올리지 않는다.

## 현행 실행 우선순위 (2026-12-27 12:29 KST)
- 명목 곡선 개선, 소자 산포, 회로 목적/제약, 실제 공식 점수는 각각 별도 판정한다. Task3의 40회 관측 표준편차에 대한 상대오차 하향 보정은 이미 [검증](dot_followup_20261225/task3_relative_loss_scale/REPORT.md)했으며 물리적 산포 예측과 함께 개선되지 않아 채택하지 않는다. 동일 가설 재실험 금지.
- Task4는 [고정 예산 p99 판정](research/dot_followup_20261227/practical_decision_validation/README_FINITE_P99.md)을 참조하되 이는 실제 독립 iid 평가 기록이 있을 때의 조건부 모델 검증일 뿐 공식 점수 규칙이 아니다.
- Task5 5.1σ 가설은 [고정 원본 그룹/별도 frontier 검증 계약](research/dot_followup_20261227/h11_original_shelf_cached/LOCK.md)으로 좁혔다. 원래 220×200 그룹·후보별 선택 및 독립 held 위험과 전체 누적 장부가 확인되지 않아 실제 검증 HOLD. 모델 위험 점 추정/불확실성과 실제 수율은 구분하고, 공식 쓰기 제약을 변경하지 않는다. 5.0–5.5σ 공개 집계의 보간을 실험 결과로 쓰지 않는다.
- Task6는 [유효한 외부 오차 구간을 조건으로 한 깊이 판정](research/dot_followup_20261227/practical_decision_validation/README_DEPTH_INTERVAL.md)을 적용한다. 해당 구간을 현재 명목 전류 데이터에서 보장하지 못하므로 실제 깊이 선택 개선 HOLD.
- 원본 데이터/실제 독립 평가 및 과거 누적 장부가 확인되기 전에는 새 MC를 실행하지 않고, 이미 실패한 탐색을 단순 반복하지 않는다. 현행 보류를 해제할 새 관측·정식 평가를 먼저 확보한다.

## 과거 연구 상태 (이하 누적 이력)
R26 K-only 검증 완료: 4개 I–V 개선 조건 모두 실패. R25의 K 관계는 탐색적 관찰로 보존. 기존 R11/R19 후보 유지. 다음 후보는 F42/F45가 근거인 공동 저복잡도 물리 carrier 검토이며 아직 새 실험 없음.


후속 전체 표본/설계 frontier 비교 및 물리적 역문제 검증은 [실용 연구 기록](research/DOT_PRACTICAL_PROGRESS_2026_12_25.md)에 보존했다. Task4·Task5·Task3 추가 실용 gate는 미통과. R27 저표본 계획은 그대로 보존한다. 다음 우선 작업은 정확한 R11 실행 소스와 기존 후보/MC 이력 확보, 동일 평가 조건의 비교 및 기존 후보 포트폴리오 최적화이며 불확실한 단일 모델의 추가 무작정 검색은 중단한다.

추가 진척: [직접 누설 좌표+물리 Vt0 역산](research/DOT_PRACTICAL_LEAKAGE_COORDINATE_2026_12_25.md)은 기존 3차 복원 기준의 6개 개발뷰에서 곡선 gate 20/20 통과. 고정 54개 조건의 최적 선택 45→50, 연속 임계치 부적합 선택 2.2416→.9569% 개선이나 누락 0→.0117% (strict decision guard 미통과). R11/R19 유지, 동일한 회로·변동 검증 계약 사전 고정 상태에서 평가할 가치가 있는 우선 후보다. 비교용 실제 R11 모델 및 MC 이력은 여전히 필요하다.

부드러운 물리적 누설 구간 B는 기존 직접 누설 좌표의 곡선 정확도를 유지(6개 뷰 24/24, 20/20), 추가 반대 방향 4개 개발뷰도 통과했으며 고정 공정변동 1,088,000 멤버십의 역산 범위 오류 338→0. 그러나 동일한 Task4 독립 정밀적분은 49개 coarse 통과 중 0개 통과: 실제 회로 위험·속도 개선 불확정. [실용성 중심 최신 연구 기록](research/DOT_BOUNDED_LEAKAGE_COORDINATE_2026_12_25.md). 명목 모델은 우선 B를 더 검증하되 실제 R11/MC 이력과 직접 비교 전 교체하지 않는다. 다음 목표는 꼬리위험을 신뢰할 수 있게 추정하고 동일 사양에서 실제 설계 개선을 보이는 것; 반복 동일 탐색 금지.

희귀위험 수치 효율 개선: [최신 속도우선·적분 검증](research/DOT_RARE_LEAKAGE_RISK_2026_12_25.md)에서 고정125 형상의 내부 위험 cap 대비 최소 9.66×/22.62×, 4096 재검증 모두 실패. 역산 12–16×·전체 위험 4.8–6.4× 가속, defensive mixture 같은 예산 평균 coarse/fine 차이 92.27% 감소. 수치효율은 개선하지만 회로 사양 통과 미입증. 동일 탐색 중단, R11 원본 및 기존 후보 MC 이력 복구와 실제 동등 비교 우선; 다른 설계 메커니즘은 명확한 물리·실용 가설과 고정된 검정으로만 진행.

최신 [등속도 누설 감소 기전 검증](research/DOT_LOCAL_ISOSPEED_MECHANISMS_2026_12_25.md): 고정 방향에서 4/6 명목 기생용량·누설 감소, q99 지연 대리지표 유지 조건에서 4/4 정밀 위험 22–30% 감소. 별도 고정 gradient 제안도 27.07% 감소. Raw 3nA/1% 모델 내 조건에서 이전 실패 3개 단일 knob 및 1개 결합 제안의 point estimate 양쪽 통과; 실제 공식·통계 안전 검증 아님, 내부 stressed guard 0개 통과, 후보 채택 금지. 기존 R11/R19 보존, 실제 R11·후보/MC 이력 확보한 동등 평가 및 물리적으로 다른 메커니즘 외 반복 탐색 중단.

[추가 Vth0 경계 및 산출물 검증](research/DOT_VTH_EDGE_AND_DELIVERY_2026_12_25.md): 새로운 4개 보류 개발뷰 32/32 곡선 게이트 통과, strict decision gate 미통과 유지. Task1 600개 동결 모델·CSV 재현, Task2 수치 7/7·명목 범위 6/7, Task3 40개 대안 형식 검증. 공식 점수 미확인, 기존 R11/R19 유지. 유의미한 기여는 알려진 soft-clipping의 소자 목적 맞춤 적용과 의사결정 검증이며 새 함수/수학 최초성은 주장하지 않는다.

[최신 실용 의사결정 검증](research/DOT_PRACTICAL_DECISIONS_2026_12_25.md): B의 후보 Top-5 재현율 93.87→97.76%, 부적합 슬롯 11/361→5/359, 관측 secant 두 지표 오차 약 81% 감소(13/16 지원 셀). 기존 cubic fallback은 누락보다 거짓 적합 증가가 10.58배라 미채택. Task3 분포 우월성 실패; SRAM 고정 480개 두 변동설정 0개 통과, WAC 실제 regret 미식별. 기존 R11/R19/R4 유지, 실제 비교자 및 고충실도 대응 관측 우선. 예비 계획은 실용적 개선·한계 중심.

[강한 비교군 및 혼합 모델](research/DOT_STRONG_BASELINES_AND_LATENT_HYBRID_2026_12_25.md): 공식 CompactNet 대비 곡선오차 96–98% 감소, 직접 cubic/RBF 대비 물리·전체곡선 일관성 우위. 직접 RBF 명목 선택 경쟁력 인정. B latent-only KRR 혼합 탐색에서 composite 25.46%, p95 누설 23.00% 추가 감소, 0 물리오류, 그러나 4/110 세부 gate 실패로 미채택. B 3회 대 cubic 5회 가상 조회비용 39.29% 감소하나 누락 tradeoff, 실제 비용 미입증. 기존 R11/R19와 frozen B 유지, 동등 회로·변동 검증 및 자료 복구가 우선.

[혼합 모델 회로 전이](research/DOT_HYBRID_TRANSFER_2026_12_25.md): Top5 97.76→99.27%, 같은 조회 예산에서 소폭 개선, 실제 비용 절감 미입증. Task3 산포 사실상 동일, Task2 수치 PASS/명목 HOLD, Task4/5 엄격 기준 신규 통과 0; 가속 역산 기존 고정 스텐실 3.9–4.7× (근경계 불확정). 모델 교체·추가 반복 최적화 중단; 독립 R11 비교 및 과거 5+5 후보/MC 계약 또는 정당한 독립 관측을 우선한다.


[경계 검증·고정 후보 위험 안정성 및 안전 제약](research/DOT_BOUNDARY_AND_SAFETY_2026_12_26.md): Lg×Tis 새 분할 873개에서 I–V 39.7%, C–V 31.9% 감소, strict 85/88 실패. 고정 5개 raw 안정적 통과·stressed 0, 역산 2.6–4.1배 가속 및 동일 판정. 수치 적분 오차가 역산 오차보다 큼. 대리모델 위험은 물리 안전의 보증 아님. 독립 참값 평가·고정 후보 검증·오차 허용량 명시를 실용적 핵심으로 두고 모델 교체 보류.


[관측 누설 오차·검증 예산 및 안전 판단 계약](research/DOT_OBSERVED_SAFETY_2026_12_26.md): 제공 CP 명목 3nA 잘못된 적합 15건, 관측곡선 복원 0건(동일 행, 예측 아님). 480개 별도 개발분할에서 B/B_RBF는 conformal 이전에도 3/6nA 잘못된 통과 0, 보정 실효성 불확인. Task3 40개/그룹은 희귀확률 보증 불충분. 5개 독립 후보 각 2000회 검증의 80% power에는 실제 위험 ≤.365% 필요. 검증 코드 8/8 테스트 통과; 실제 정답 회로 평가자 미제공, 후보 교체 보류.


[WAC 깊이 경계·물리 기전 분리 검증](research/DOT_WAC_MECHANISM_TRANSFER_2026_12_26.md): 실제 제공 WAC 데이터에서 직접 RBF 깊이 경계 Ion/Ioff 오차 공식 baseline 대비 97.25/96.58% 감소. 동일 깊이 부재·53 근접 쌍의 Rs 하락/Cside 증가·Ioff 깊이모델 악화 관측. 기전 제한 residual은 모든 CP depth residual 대비 Ion 58.8%, Ioff 77.9% 감소, 후속 개발 gate 56/56; 기존 CP secondary guard와 실제 FO3 optimum 미확인으로 R4 유지. WAC 반복 proxy optimizer 중단, 실제 paired depth 평가 또는 정확 R4 자료 우선.


[WAC 의사결정 검증·구성량 및 모델 합의 분석](research/DOT_WAC_DECISION_VALIDATION_2026_12_26.md): 합산 CP·단순 기전/분리형 depth 모델 gate 미통과, Ieff가 noisy-CP 지연 proxy 오차 지배. 53쌍에서 Ion-only 33/53, full 51/53, restricted 50/53; 대체 reference에서 full 51/restricted 48. 두 모델 합의 조건부 49/50, material proxy loss 0, 3 보류(실제 안전·최적성 보증 아님). 실제 목표 개선은 미확인, R4 유지 및 동일 proxy 탐색 종료. 정확 R4/R11·독립 paired FO3 관측·과거 MC 확보가 다음 실질 관문.


[일함수 기준 문턱전압 잔차 모델 및 전체 검증](research/DOT_THRESHOLD_OFFSET_2026_12_26.md): 입력 Vth0를 기준으로 추출 Vt0 잔차(전압)를 학습. 2400 OOF offset_RBF I–V 64–76%, C–V 60%, Ioff p95 81% 기존 B_RBF 대비 개선, 80/80; 26 개발뷰 254/260, spacer 80/80. 실제 제공 곡선에서 가장 강한 명목 후보, 공식 점수/회로 safety 미입증. 고정 회로 raw/stress 판단 유지, exact 대비 6.5–7.5배 가속; Task2/3/5 실질 개선 없음, WAC Ioff 추가 개선이나 FO3 미확인. R11/R19/R4 유지, 별도 동결 대안 비공개 보존.


[공식 기준 회로 위험 추정·제약 민감도 검증](research/DOT_REFERENCE_RISK_DIAGNOSTIC_2026_12_26.md): 공식 3nA는 숨은 채점 표본 p99; 공개 모델-only 적분 기준 p99 약 2.64–2.70nA, 8 seed×2000 helper MC 평균2.81nA. 실제 모집단 편향/transfer calibration 아님. hypothetical 1.134× leakage scenario에서 고정 다섯 raw pass 5→1, 기존 stressed0 유지. nominal upper screening false 선택 92.8% 감소하나 누락5.76×/regret4.39×로 미채택. 실제 독립 평가/정확 R11/R4 archive 확보 최우선, 기존 모델·guard 보존.


[지원 기반 위험 우선 INV 및 SRAM 기전 검증](research/DOT_RISK_FIRST_SRAM_MECHANISMS_2026_12_26.md): 새로운 입력 지원 256개 pool, 16/16 두 모델·시드 stress 통과, 속도 guard0. 동일 reference proxy 대비 최선6.32% 낮음(실제 score 아님); private 보수 후보 보존. SRAM Lg/Tsh 유효면적+Tsp 결합 균형 마진 평균 최대22mV·읽기전류+1.4µA, R19/geometry-residual strict1/18, naive kit 및 합성 adverse AVT 0; 독립 Task3 잔차 AVT SD MARE9.30 vs naive+geometry16.60%. 실제 회로 안전 미확정; guard 및 과거 후보 유지.


[지원 기반 SRAM 및 고정 FD 후보 비선형 검증](research/DOT_SRAM_NONLINEAR_VALIDATION_2026_12_26.md): 신규 입력 지원도 64×3/총 282 합법 셀, 결합 기전 57/63·24/27 paired improvement 네 AVT 모두 재현, robust strict0. full residual FD 통과 고정5개를 3 AVT×4 seed×2000 제공 nonlinear helper model MC(120000 modeled draws) 후 strict0/20 each; raw 4-seed 통과0/5 each. WM6 선형 근사 대비 −13.62mV 중 −10.83mV가 추가 SD penalty, 원인 모델 수치 분석일 뿐 실제 SRAM safety 아님. 새로운 후속은 비선형 margin 안정성을 고려한 사전 고정 검증, 실제 oracle/원본 자료 우선. 기존 후보 미변경.


[동일 면적 SRAM 폭 변경과 비선형 쓰기노드 분해](research/DOT_SRAM_WIDTH_NONLINEAR_2026_12_26.md): 기존 282개 FD 셀의 +1/+2nm PU 동일 면적 대안 564개는 네 AVT 모두 raw/strict0; 고정5개 240000 모델 MC 멤버십 역시 0/120 통과. full residual 평균 WM6 −36.85/−86.21mV. PU 폭 이탈 75.20→1.28%지만 전체 이탈99.00→96.05%. 이전 60회 동일 난수 재현의 추가 WM variance 97.76%는 write-node vw 기여; 기존 후보/guard 미변경, 이 폭 변경 방향 폐기. 소자 모델 개선·독립 평가·원본 복구 우선, 실제 SRAM 안전·공식 점수 미입증.


[SRAM 쓰기 노드 상호작용·관측 전류 교차점 검증](research/DOT_SRAM_WRITE_NODE_CURVATURE_2026_12_26.md): 동일 40000 model draw에서 vw 비선형 분산의 geometry×Vt signed contribution 56.83%, PG×PU62.31%. PG r=1 교차3.97%에서 선형 근사 잔차 제곱72.14% (연관 진단, 물리 인과 아님). 고정 shared logN+.2/+.4 216/150 합법 paired FD 새 strict0, current+1.65/3.36µA·WM6 −1.69/−3.57mV. 기하 지원 단독 개선은 NN 손실, candidate 미채택. 제공 held 곡선 1200 인공 n/p쌍의 교차점 PWL proxy .11743→.09358mV, 10/10 수치 gate; 모든 모델 coarse bracket1197/1200, PWL/PCHIP 차1.111mV로 실용 우위 미입증. SRAM 동일 proxy 탐색 STOP, 독립 평가와 원본 이전 최우선. 기존 guard 유지.


[Task3 제공 관측 산포의 재현성과 실제 개선 여력](research/DOT_TASK3_VARIANCE_DECISION_2026_12_26.md): 동일 160그룹×40 제공 MC 관측. 기존 B_RBF MARE9.286%, 직접 SD 9.985–10.355%, bounded shared AVT9.471%, offset nonlinear QMC9.296% (1310720 모델 기하 멤버십). n40 가정 보정9.132%는 1.79% 상대 개선뿐이며 RMSE·proper score 악화; 숨은 sigma 대상 불명, 미채택. 256 half split 순위 일치55.54%, observed joint covariance 기존 −.821992 vs label−.821860, 추가 auxiliary fit gate 실패. n 공식 test input NN15/20, p19/20. Task3 반복 head 확대 STOP, 기존 잔차+기하 유지 및 실제 독립 평가 우선. 정확한 모집단 산포·공식 점수 미확인.


[Task2·Task4 관측 방향성 및 고정 후보 비선형 FO3 검증](research/DOT_TASK2_TASK4_OBSERVED_AND_NONLINEAR_2026_12_26.md): 제공 보류 206 secant offset vs B_RBF Ioff −81.83%, Ieff proxy−38.18%, 16/16 수치 gate; 방향 이미 일치. Tsh 5fold +52–57µV, held 오차 sensitivity 모든 5 경계 포함. 1200 인공 n/p 보류쌍 timing proxy MARE .033087→.020414%, top5 25/25 양쪽·regret0, 실용 선택 차 미입증. 기존 risk-first16 공급 nonlinear helper model MC 2모델×4seed×2000×16=256000, raw 모든16 통과, stress empirical all4 0, strict speed0; worst-tape/model 최고 reference 대비4.01% proxy improvement. 기존 speed-first5 in-box stressed risk alone >target 양 seed, support-only 해결 불가. Width 가상 재배분 최대1.23% gain 대비 최소9.58–11.53% 필요, 낮은 Vg 구동력 병목. 추가 동일 proxy optimizer STOP, 진짜 독립 평가 또는 새 물리 근거 우선. 공식 점수/실제 안전 미검증.


[누적 가설 지도](HYPOTHESIS_LEDGER.md): 가설 ID·사전 잠금·실험 수치/반례·원인·다음 검증을 연결하고 매 유의미한 연구 뒤 갱신한다. 다음 실질 가설 H4a는 안전 후보의 낮은 게이트 전압 구동력 부족과 관측된 누설/전류 trade-off. 제공 관측의 fixed input-only secant에서 먼저 새로운 방향을 확인하며 기존 proxy 탐색 반복은 중단한다.


[H4a 저게이트 구동전류 개선과 관측 증거 한계](research/DOT_H4A_LOW_GATE_DRIVE_2026_12_26.md): 동일 관측 206방향 Pareto 1/206 공식방향, 0 reverse, bilateral0. 새로운 근사 등누설 504/512 input edges 중 7/7 matched, .01dec 각3; anchor 주변 모든 합법 방향 관측 비교0, Vth0 방향 n2/p3 지원 부족. 132 model iso-leak local stencils, 18 가상 방향 drive≥10% 및 CL 비증가0; speed guard0. CP 가상 분해 low-gate deficit electrostatics 85.5/91.1%, 단순 Vt0/SS·DIBL 복원시 누설도 증가. 가설 H4b: 같은 누설에서 낮은 n/SS를 실현하면서 K/Rs 손실이 충분히 작아야 함; 실제 matched I–V 필요. 다음 실험은 관측 SS 응답 확인/독립 paired evaluation 또는 동결 실용 검증 준비. 기존 후보/guard 유지.


[H4b 동일 누설 SS·전류·전체지연 상충 검증](research/DOT_H4B_MATCHED_LEAK_ELECTROSTATICS_2026_12_26.md): 제공 2400 OOF 관련 half-gate MARE offset n/p −75.48/77.08%, 고Vth·얇은 Tsh 61/63 보류 −74.71/84.57%; 24/24 gate. 동일 Ioff 직접 n−1 20% 가상 개선 nominal+spread 지연3.53% A, strict0; ideal n=1은 비실현 가상. 합법 Tsh−.5nm 12/16 공통 nominal Ioff root, A 저게이트 +9.57%이나 high−1.51%, K−4.7%, Ieff−.91%, CL−.805%, delay+1.08%, strict0; 실제 평가 없음. H4b 조건부 가설 성립·허용 Tsh 실제 설계 개선 기각, 직접 관측 부족. 추가 동일 knob 재탐색 중단; independent matched evaluation protocol 및 실용 계획 유지.


[H4c 전류 보완 결합과 고정 speed-first 후보 비선형 검증](research/DOT_H4C_TRANSPORT_COMPENSATION_AND_PORTFOLIO_2026_12_26.md): 고정 Tsh−.5/logN+.2 factorial matched A7에서 도핑 high drive+.93%/Rs 감소, joint low +6.49%·Ieff−.189%·CL−.807%이나 p99 proxy+.790%; all combo A10/B6 max joint Ieff+.799%, speed0. 직접 관측 joint n19/p9(sparse) n의 Pareto0; 8D support6→10이나 anchor-local matched0. 가상 equal-Ioff K/Rs 최대 시험도 speed0. 별도 기존 speed-first5의 2모델×4seed×2000 nonlinear helper 80000: 같은 고정1개 raw3nA+기존 speed all-seed 통과, own-reference worst-seed/model16.266% 지연 감소. strict stressed0 유지, 후보 채택 아님. H4c 단일 조합에 대한 근거 보존 및 동일 proxy 탐색 STOP; 독립 참 평가와 원본 archive 우선.


[H4d 고정 우선 후보의 신규 난수·독립 QMC·지원도 검증](research/DOT_PRIORITY_CANDIDATE_HOLDOUT_2026_12_26.md): 이전 raw+speed 유일 1개 고정, 신규 8seed×2모델×2000 공급 helper32k model memberships raw+speed all8 양쪽, worst 옛 reference 대비16.299%; stress empirical0·기존 조건부 strict 실패. 신규 q32768×2 시드×2모델 raw .315%, stress .79%, integrated p99 2.048–2.051nA. 가상 leakage+20% old QMC raw 최대.599%, stress fail. 명목 box exit71.6%, both NN near44%, 정확한 주변 관측 n0/p2, 실제 평가 불가. Private 고정 입력·평가계약 보존, 제출/채택/guard완화 없음. 동일 모델 tape 반복 STOP, actual independent evaluator 및 원본 archive 우선.


[독립 평가 접근·산출물 재현·예선 준비 점검](research/DOT_EVALUATOR_AND_REPRO_READINESS_2026_12_26.md): 공식 반도체 정답 시뮬레이터 비공개 확인, 현재 독립 scorer 경로 없음. 9개 비공개 ZIP CRC 통과, 3개 Task1 600×70과 B Task3 40×4 재실행 byte-identical. R11/R19/R4 원본 미발견. 실제 5쪽 비공개 검토용 PDF 작성(공식 HWPX 아님), 공식 양식·자격·실제 자원 확인 필요. 신규 모델/후보 변경 없음. 동일 surrogate 반복 중단 유지.


[동결 Task1–3 산출물·검증기·공식 예선양식 복구](research/DOT_TASK123_FROZEN_DELIVERY_AND_TEMPLATE_2026_12_26.md): Task2 모든 모델 7×7 복원·이전 집계 exact, 독립 max4.73e−12pp, 7/7 수치·6/7 내부 nominal HOLD 그대로. Task3 동결 대안 40×4 두 개 독립 max6.94e−18; B 대비 예측차 .134/.222%는 오차 아님, 한 학습그룹 제외 최대 .81%로 기존 선택 유지. 16/16 구조검사 테스트, 각 가족 Task1–3 형식만 통과·4–6 누락. 공식 익명 HWPX 원본 복구, 본문5쪽(참고·6 제외), 팀명/역할·자원 확인 필요; 이름/소속/연락처는 계획서 금지. 신규 모델·후보 채택/제출 없음.

공식 HWPX 편집용 비공개 초안 생성: 19필드/8표/ZIP/XML 구조 독립 검증 통과, 팀명·역할·자원 미확정, 개인정보 배제. 한컴 native 렌더 불가로 본문 5쪽은 아직 확인 필요. 원본·초안·텍스트 대안 별도 제공, 제출 아님.


[제공 관측 설계요인·저게이트 상호작용·기생 R/C 분해](research/DOT_OBSERVED_DESIGN_FACTORS_AND_RC_2026_12_26.md): 2400명목행, broad Vth0 off/on/Vtsat·W Cgg 8/8 bootstrap top. 실제 7 knob은 Vth0 보상 제외, W 포함. 지원 상대 reference 16/16 top3 동일, .65 radius 표본부족. 고Vth0에서 Lg 저게이트 연관 2.28–2.49×; 40개 고정 2×2에서 Lg×Vth0/Tsh×Vth0 저게이트 양극성 4 material, 나머지36 미충족. 관측 noisy CP 기생 분해 Tsp Rs+31%/Cside−26~29%, W Rs−26%/Cside+30%, 38개 material legal sign 모두 유지. 공식 문제 p4–5 단계형 동일모델·기생 R/C 해석 확인. 설명·기전 확인이지 동일누설 FO3·실제 설계 개선 아님; 독립 평가 이전 모델/후보/guard 유지. 신규 source simulator 없음.


[동일 checkpoint 단계 재사용 및 보정된 R/C 검증](research/DOT_CANONICAL_STAGE_REUSE_AND_ADJUSTED_RC_2026_12_26.md): Task2 3개 exact checkpoint load·no-fit·live state 고정·이전 CSV byte parity, 7/7 numeric/6/7 nominal HOLD. 동일누설 21개 산술 분해 load 5/7·drive 2/7 지배(고정분할 CP 한계). Stage guard 20/20. Task4 기존 동일 형상 배열106/106·nominal56/56 exact, CP108/120 strict HOLD는 F/C layout difference 재현·기존 MC 미재검증. Task5 같은5개 nominal old parity exact; Task6 WAC 동일 nominal load+별도 기존 depth residual 112/112 metric·56/56 gate exact, 원 R4 미발견. 실제 제공 noisy CP 8입력 조정한 R/C 72/72 material 방향 일치, 16/16 top3 stable, Tsp Rc 증가/Cgc 감소·W tradeoff 등 유지. 단일 offset Task1–3 연구용 비공개 ZIP 생성; 기존 4–6 미완료/guard·채택 유지.


[설명 전용 R/C 구성비 모델](research/DOT_EXPLANATION_COMPOSITION_HEAD_2026_12_26.md): 기존 fixed share vs geometry ALR (degree2 Ridge fixed) 2400 OOF fraction MAF 90.43–91.76% 감소, 4/4·20/20. 기존 16 경계뷰 2793 memberships 8/8 pooled 32/32 individual, 최악89.86%; C 선형 약간 우세라는 부정 결과 유지. true-held-total 조건부 component contrast MAF3.429→.065pp, 방향245/287→287/287, 지배부품84/136→136/136; 총량 재구성 1e−15 이내, 독립 parity. 이는 제공 noisy CP 설명 정확도만 개선, frozen carrier·후보 변경 없음. WAC component-depth multiplier가 불변성을 깨는 예외가 있으므로 별도 사전 잠금 held WAC 관측 transfer 검증 없이는 적용 금지.


[구성비 head WAC 관측 전이 검증](research/DOT_WAC_COMPOSITION_ANCHOR_TRANSFER_2026_12_26.md): 동결 nominal 총량/기타 CP 그대로, 동일 WAC depth residual 조건. depth4 Ion MARE .183873→.109549%(40.42% 감소), hash4 .247543→.051329%(79.26%), all8 개선. Ioff mean5/8 악화, G1 11/16 means·16/24 tails fail, G2 56/56+40/40 pass, G3 9/12+42/48 fail(직접 RBF Ion 우세). Noisy Rs/Cside 및 proxy 개선이나 실제 FO3 아님. 독립 A/B+direct controls exact parity. 동일1280 held membership에서 component multiplier 비균일, 재적합 보상 Rs/Cside 순 변화 mean abs .953/.940%, 기하 파티션 효과 크게 상쇄. **공식 선택/기존 R4/guard 유지, 반복 WAC 혼합 탐색 STOP**, 긍정·부정 결과 보존.


[동결 OOF 예측의 관측 해석 충실도](research/DOT_HELD_PREDICTION_EXPLANATION_FIDELITY_2026_12_26.md): 기존 네 arm 2400행 exact replay 숫자308/308·기타1154/1154, 비공개 endpoint 보존. Global rho 설명오차 −46.9%, adjusted step −76.1%; 두 모델 rank/sign 모두 이미 다수 exact. 층별144 slope −83.6%, contrast −81.3%이나 n-Cgg 미세 악화로 전체 screen 5/7 fail. Median 40 interaction 오차 −74.8%, material 4개 −88.9%; 기존 중요 sign/gates 둘 다 동일, 새 정성 순위 이득 없음. 사용자 요청과 실용성 원칙에 따라 기존 offset 명목 우위/회로 검증 조건 및 R11/R19/R4 변경 금지. No new carrier/candidate/score. 같은 해석 metric 미세차 반복 중단.


[예선 계획서 최신 과학적 근거 통합](research/DOT_PRELIM_EVIDENCE_CONSOLIDATION_2026_12_26.md): H4g 설명 전용 구성비 정량 개선, H4h WAC 전이 기준 실패 및 H4i 정성 동일을 4개 공식 양식 필드에 반영. 19필드·8표 구조 검증, 실제 한컴 페이지 수/사람·자원 항목 미확정. 신규 실험·후보 채택 없음. 기존 실험 반복 중단 유지, 다음 유의미한 실험은 독립 평가/원본 확보 시 실행.


[SRAM 면적–쓰기 마진 상충 및 독립 검증](research/DOT_SRAM_FEASIBILITY_HEADROOM_AND_OBSERVED_DOPING_2026_12_26.md): PG-only 1.25% 절감에서 두 residual AVT raw 5/5 all4, naive 0/5; 0% 전체 raw2/5·strict0/5, 기존 ≥2.5% guard 미충족. 540/540 독립 bitwise. 음의 logN broad 관측 방향 긍정이나 실제 역할 지지 부족 HOLD, 미실행. 비선형 분산 추정 MAE −32.68%이나 거짓 통과 증가로 미채택. 기존 모델·후보·guard 유지. 실용적 다음은 고정 pool FD 오선별 검증(새 설계 아님), 동일 PG 탐색 STOP.


[동일 난수 비선형 SRAM 탈락판정 수치 가속](research/DOT_SRAM_NONLINEAR_REJECTION_ENCLOSURE_2026_12_26.md): 기존60 tape/120000 모델 memberships exact, k12 strict60/60·raw51/60 조기 제외, false rejection0·raw9 exact fallback. per-call median wall−49.67%, ids56 vs133; 계산 gate PASS, 새 설계 성능이나 실제 안전성 아님. 기존 guard 유지, 고정 282 pool의 FD 누락 여부 별도 잠금 검증 진행.


[고정 282 pool 비선형 FD 누락 재검증](research/DOT_SRAM_FIXED_POOL_NONLINEAR_RECHECK_2026_12_26.md): 259 지원 적격, 256 pilot strict1(기존 FD 통과), raw6. 직접 FD-reject6·FD comparator6 중복1, fresh 4×2000 holdout 44/44 유효 strict0 raw2, all4 raw/strict0/11; adverse 미실행 per lock. 총154304 모델 draw·별도14100 deterministic FD 복원. 독립 선정/난수/비용 재검산, 결과 HOLD. 동일 SRAM pool 탐색 종료, 정식 score/물리 안전 미확인, 후보/guard 유지.


[공식 raw 사양 중심 SRAM 중간 면적 비교](research/DOT_SRAM_SCORE_FACING_INTERMEDIATE_AREA_2026_12_26.md): 6 area×5 fixed controls×4 fresh seeds×3 mode 360/360 valid,720000 model draws. Full residual+p95 raw all8 1.25/1.5/1.75/2/2.25/2.5%→5/5/4/2/0/0; naive raw 0, old strict all12/area guard0. 2% observed conditional frontier, 공식 점수 미확인. 기존 채택/guard 그대로. 별도 고정된 기존 설계 portfolio fresh 검증 예정.


[SRAM 최고면적 우선 5개 provisional portfolio 독립 확인](research/DOT_SRAM_SCORE_FACING_PORTFOLIO_CONFIRMATION_2026_12_26.md): 기존30개 중 geometry distinct 5 (1.5×1,1.75×2,2×2), new 60 calls/120000 model draws. Residual best2% all4, p95 raw counts5/0/5/3, best2/0/2/2%; primary raw all8 0/5, all12/strict0. 공통 난수 실패로 5개 분산만으로 안정성 보장 불가. 기존 후보/guard 유지, no adoption, reserve-policy 별도 한 번 검증.


[SRAM 낮은 면적 절감 여유 후보 포함 정책](research/DOT_SRAM_SCORE_FACING_RESERVE_POLICY_2026_12_26.md): 기존30개만 사용한 max-area vs reserve 5 each/union7 fresh84 calls,168k. Primary residual+p95 best area max 0/2/2/0%, reserve1.5/1.75/1.75/1.5, any-feasible2/4→4/4, worst0→1.5%, all8 fixed rows0→2. Naive sensitivity all0, old guard0. Model-relative portfolio utility, official score/true safety 미확인; 같은 family STOP·no adoption.


[공식 raw 점수 중심 Task4 누설 여유 및 고정 pool portfolio](research/DOT_LOGIC_SCORE_FACING_P99_AND_PORTFOLIO_2026_12_26.md): 두 기하×5 Vth targets+anchors, fresh2model×4 seed, 104 calls/208k, raw 8/8 all12, strict0. Priority gain16.17→18.29%@2.55 but hypothetical F1/F2 2/8·2/8. Supported conservative2.2 gain12.82%, F1/F2 8/8 극박한 margin, strict0. 기존256 pool portfolio 5 distinct, 96000 modeled memberships, raw5/5 all8 but new intended targets0/4, worst paired gain16.1877→16.3612% (+.1735pp), no added coverage; strict0. 공식 score 미측정, guards 유지, 동일 sweep STOP.

[동결 후보 오차 여유 재집계·비공개 실용 handoff](research/DOT_SCORE_FACING_PORTFOLIO_SLACK_AND_HANDOFF_2026_12_26.md): 추가 MC0. H4j priority 5-target worst paired gain raw/F1/F2 18.2938/17.5772/16.8929%, H4k 별도 bank 16.3612% all. H5h reserve margin-loss scenario ceiling +7.0058mV vs max −.9541mV, 가상 −4mV/−1µA 4/4 vs1/4 tape. 실제 오차·안전 보증 아님. Task4 3개 대안 5행/Task5 reserve5 비공개 동결 양식 165+65 exact, 검증16+10 통과. Task6 missing, 기존 후보·guard 유지, 채택/제출 아님.

[실용 후속 5가설 검증](research/DOT_FRESH_SCORE_MECHANISMS_AND_DECISION_LIMITS_2026_12_26.md): PD−1nm 동일면적5,120k 기존 paired tape 재평가, WM6 +.508mV/RM6 −3.483mV, slack+0.565mV(<2), strict0 STOP. 관측 support envelope high miss35→10/243, width+2% FAIL; H4j n high5/5 vs H4k2/5. WAC 25 overlapping fit scenarios, minimax worst-mean .03678→.04607% FAIL; observed depth association Ion/Rs 개선·Cside tradeoff/Ioff worsens all4. Task3 draw-index alignment 6400 observed, 0/4+0/4 gates. 검증 코드/집계 보존, 후보·strict·R4 그대로, Task6 미확인, 동일 반복 금지.

[동일 예산 파레토 다목적 제약 최적화](research/DOT_PARETO_CONSTRAINED_OPTIMIZATION_2026_12_26.md): Task4 NSGA-II 128 vs Sobol128 공통32, raw conditional feasible64 vs21, front30 vs13, best17.2160% identical, gate FAIL no holdout. Task5 64 vs64 256-pilot area2.454 vs1.601%, HV 낮음; locked10×3×4×2000 fresh 0/4 양쪽, WM6 병목, strict0. 기존 후보/guard 유지. Finite portfolio H5f 288→5 front, H5h coverage3/5 unknown; H4j retrospective F2 3→4/4 but raw speed declines. 다음 핵심 저비용 fidelity, 동일 탐색 반복 금지.

[SRAM 동일 2000 tape nested 평가 정밀도 진단](research/dot_followup_20261226/sram_nested_fidelity/sram_pareto_fidelity_audit_20261226/REPORT.md): prior locked15×4×2 modes, 120 replay calls/240k reused draw memberships, full exact120 and no new tape. Pooled 60 (13 full raw+): prefix256/512/1024 FP/FN 5/1,2/1,2/2, WM6 MAE11.54→4.87→2.55mV; seven 256-blocks FP31/FN22 in420. Reserve block agreement67.9%, all failures WM6. No physical truth or guaranteed optimal fidelity, 1003 static checks. New fixed input-budget racing comparison separate in progress; old guard unchanged.

[고정112 후보 단계적 평가 예산 racing 비교](research/dot_followup_20261226/sram_pareto_budget_racing/REPORT.md): 균등512 vs256→28×1024→7×2000, 논리 budget 57,344 vs57,008/mode. 새 공통2000 tape 전체224 calls/448k actual, 112/112 WM6 fail, uniform/racing selected5 동일·raw0. Gate HOLD_DEVELOPMENT_STOP; no fresh confirmation/guard/adoption. Infra interrupted≥192 lost, 동일 계획 재실행·checkpoint, 총 actual≥416/832k, 독립 추가 실험 아님. 검산224+74. 다음 가설 정확 기존 reserve warm-start feasible trust-region vs matched Sobol, 고정 예산·full fidelity, 동일 broad search 중단.

[정확 reserve warm-start 파레토 trust region](research/dot_followup_20261226/sram_warm_trust_pareto/REPORT.md): matched32 each, common8 (exact old5+3), full2000×2 AVT×2 fresh tape, 224 actual/448k. All5 old anchors raw all4 on this bank; Sobol14/32 vs Pareto27/32, front11/25, HV .93270→.92405, fixed best area1.776895→1.819396% (+.0425pp <.25 gate), comparable slack .518→.188mV; old preferred strict+area0, full naive unknown. Static exact224 receipts+192 support+101 arithmetic+8HV independently verified. Gate HOLD_DEVELOPMENT_STOP, no held, no adoption. Warm-start and Pareto useful candidate exploration, score superiority not demonstrated; stop same-family retuning without new evidence.

[제약경계 직접 최적화·최신 AI 첫 실험](research/DOT_MODERN_AI_AND_CONSTRAINT_CONTINUATION_2026_12_26.md): Task4 implicit tail-root LP dev+.597pp vs Sobol, fresh min paired +.453pp, raw8/8 but F2 6/8/stress nonregress FAIL. SRAM actual nonlinear LP124/248k area1.75→1.85874 (+.109<.25), 2/3 fraction feasible. Observation role support14/14 joint0; feasible-tradeoff retrospective. Official TabM0.0.3 CPU fixed K8 train-only WAC8 outer views: Ion .4002% vs .2157 restricted, Ioff .000270 vs .000262, 47/72 gate FAIL (one setup only). Nominal implicit gradient150/150. User requests varied training config/loss; nested/HPO and endpoint-aligned loss tests active, no held tuning/nominal change. No adoption/actual scorer.

[WAC 물리총량 기반 최신 AI 학습 비교](research/DOT_MODERN_WAC_NESTED_AND_STRUCTURAL_LEARNING_2026_12_26.md): 실제 TabM0.0.3 Huber96/192, 3총량 Huber256, 동일 목표 Ridge, crossfit, endpoint loss, geometry polynomial 및 TabICLv2 비교. 새 공통 RMS scale 동일 256 epochs/seed/batch의 순수 대조, 8/8 Ion .088753→.072956% (-17.8%), 56/56 noharm, Ioff 사실상 동일. 다른 기하 해시 4개 재분할 .070096→.059952% (-14.47%), 4/4 개선, 28/28 noharm, Ioff +.210%. 두 실험 모두 강력한 direct RBF Ion 대비 열세와 joint gate FAIL, 채택/공식점수 없음. High-depth2 .132432 vs RBF .070079, low-depth2 .030514 vs RBF .080498. [실용 구간 분석](research/dot_followup_20261226/modern_wac_structural/wac_scale_practical_panel_audit_20261226/REPORT.md). 모든 구형 strict/후보 유지.

[리뷰어 피드백 기반 점수 결정 재우선화](research/DOT_SCORE_FACING_REVIEWER_DECISION_REPRIORITIZATION_2026_12_26.md): 공식 Task4/5 best-of-five와 개별 spec 위반 0, 기존 strict 안전 지표 분리. 새 공동 bank Task4 48×2000, raw40/40, 최악 joint best18.78041% vs anchor16.65007, F2 worst17.81902, strict HOLD;5 full designs/3 base. Task5 fresh48×2000, best area mean/worst1.75→2.0%, all4 coverage, 5 full/4 base, strict0. Task6 기존 full/full 15-row provisional 재현/공식 schema 검증, .036777% modeled regret vs common RMS .159196%, 10/15 depth changes 실용 gain 미입증 STOP WAC prediction-only. 기존 R11/R19/R4 미복원/strict 유지; owner-only 3 CSV NOT_SUBMISSION 전달; no actual hidden score or submission. Next: preliminary plan evidence and official scorer/format/eligibility, only new material decision evidence not repeated proxy search.

[Task5 후보 5칸을 최고점 1개 방식에 맞게 재배분 (H5j, 제안)](research/DOT_SRAM_SLOT_VALUE_2026_12_26.md): 새 회로 계산 0, 공개 집계만 사용. 형상별 쓰기 마진을 복원해 공개 통과 개수 120/132 정확 재현(최대 2개 차이), 형상·면적 추정에 쓰지 않은 시드 4개 RMS 1.13mV. 현재 1.25/1.5/1.5/1.75/2.0 → 제안 1.25/1.5/2.0/2.25/2.5, 기대 절감률 1.98→2.37%(+.39%p), 7개 오차 가정 모두 +.07–.39%p, 시드 24×변동 2의 48경우 중 악화 0. 현재 1.5% 하나와 1.75% 칸의 기여는 .000/.002%p. G1 전체가 틀릴 확률이 약 62%를 넘으면 현재가 유리. 비공개 확인 실험 [LOCK](research/dot_followup_20261226/sram_slot_value_20261226/LOCK.md) 전 채택 없음, 기존 strict/STOP/후보 유지. Task4는 변경 없음(2.55nA 후보는 기준 소자 대비 누설 .973, 실제 여유 약 3%). 공식 점수·실제 안전 미확인.

[물리식 발견과 파레토 재탐색 (H6, 진행 중)](research/DOT_PHYSICS_LAW_DISCOVERY_2026_12_26.md): 곡선 58점에 잡음이 없음을 확인하고 유효 값 7개를 표보다 약 1,000배 정밀하게 역산. 숨은 소자 모델을 짧은 물리식으로 복원해 학습 소자 2,400개의 곡선을 반올림 한계(Id–Vg .000007 decade)까지 재현. 공식 베이스라인을 이 식으로 채점하면 README 모의 점수(55/51/47/20/0/0)가 55.4/50.5/46.5/17.2±1.6/0/0으로 재현됨. 식의 형태·계수·후보 좌표는 공개하지 않음. 이 식 위에서 전체 변수를 최적화해 Task5 기대 최고 절감률 1.98→3.75%(선형 환산 40→75점), Task4 지연 개선 21.7%(87점)인 5칸 조합을 만들고, 새 시드·공식 도구·물리식을 쓰지 않는 커널 모델로 교차 확인. 원 보고는 기존 H5j 제안의 대체를 제안했다. 다만 H6의 수치는 전체 제공 데이터로 추정한 자체 모델 및 동일 모델 기반 평가 결과로, 정답 생성용 시뮬레이터에 접근하거나 공식 점수를 검증한 것이 아니다. [독립 근거 검토](research/dot_followup_20261226/joint_physics/h6_independent_evidence_20261226/REPORT.md) 기준으로 기존 후보 대체 여부는 HOLD.

[모형 기반 탐색 경계와 SRAM 꼬리 (H7–H8)](research/DOT_LIMIT_AND_REAL_YIELD_2026_12_26.md): 보고된 Task5 면적 절감 3.88%는 해당 탐색에서 관찰한 값이지 증명된 전역 상한이 아니다. 4.2σ는 모형 실패율의 정규 등가값이며 실제 수율이 아니다. 과거 직접 계수는 일부 설계의 2,000회 제한을 초과했다. 지정 해석 항목의 모델 기반 근거를 보존하되 [독립 감사](research/dot_followup_20261226/h8_independent_tail_rule_audit/REPORT.md)의 한계를 함께 적용한다. 자체 시뮬레이션을 통한 추가 학습 데이터 생성은 금지된다.

[H9: 모형 기반 합격선 인근 꼬리 비교](research/DOT_TAIL_WITHIN_BUDGET_2026_12_27.md): 공개 집계에서 123,156개 설계 멤버십, 합격선 인근 1e-5대 직접 실패 989 대 IS 예상 990.8 및 Gaussian 예상 8.2를 보고했다. 1e-5/1e-4 두 구간 직접/Gaussian 비 120.61/102.04는 [독립 검산](research/dot_followup_20261227/h9_public_count_audit/REPORT.md)에서 확인했다. 실제 통과 셀만의 현상, 개별 위험 순위, 최적화 인과기전 및 100–840배 전체 범위는 미확인이다. 칸 간격 변화 +0.01%p는 동일 식 비교로 독립 점수 개선이 아니다. 스크립트 내 2,000회 주장과 누적 준수는 구분한다. 과거 초과 이력 및 정확한 원본·장부 미확인으로 새 후보 채택과 MC는 보류한다. 다음은 이미 보존한 셀별 결과로 통과 여부, 표본 분모, IS 가중치와 누적 이력을 검증하는 것이다.

[합격한 셀의 실제 수준과 비트라인에서 재는 쓰기 여유 (H10–H11)](research/DOT_PASS_LEVEL_AND_BIT_LINE_MARGIN_2026_12_27.md): H9 감사의 네 가지 질문에 답함. 새 셀만 쓰고 합격 판정·예측·실패 세기의 난수를 분리, 셀마다 2,000회 이하. 공식 기준에 합격한 셀 102,032개에서 실패 698번(예측 680.7, 정규분포 계산 0.025), 모형 안의 실제 수준은 중앙값 4.7σ. H9b의 최적화 원인 설명은 틀려서 정정. 원인은 여유를 셀 안쪽 전압으로 재는 것이고, 같은 실패를 비트라인 전압으로 재면 같은 표본의 평균/σ와 실제 수준의 상관이 0.26에서 0.99로 오름. 이 기준을 제약에 더하면 면적 0.6%p로 실패율이 약 70분의 1. 공식 채점은 셀 안쪽 여유만 보므로 제출 후보는 그대로. 다음은 보고서 검토와 주최 측 문의(한도의 뜻, H7d).
