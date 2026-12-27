# 실험 → 가설 → 검증: 누적 연구 지도 (ASK Track 1)
**2026-12-26 01:53 KST.** 연구 목적은 대회 설계 성능을 개선하는 것이다. 실패한 최적화도 다음 가설을 좁히는 결과로 보존한다. 무한한 동일 모델 재탐색을 하지 않는다. 아래 가설은 독립 실제 평가를 수행하기 전에는 공식 점수/실제 물리 안전에 대한 결론이 아니다.

## 1. 살아 있는 발견과 다음 질문

| 가설 ID | 관측 근거와 검증 결과 | 판정 | 다음 질문 / 반증 기준 |
|---|---|---|---|
| H1. 입력 일함수 기준값이 문턱전압 학습 난도를 낮춘다 | 2,400개 제공 보류곡선에서 Vt0−Vth0 잔차 모델이 기존 B_RBF보다 I–V 오차 64–76%, C–V 60%, Ioff p95 81% 감소. 26 경계뷰 254/260 통과. 다른 6 CP 고정. [증거](research/DOT_THRESHOLD_OFFSET_2026_12_26.md) | **재현된 가장 강한 긍정 결과**(제공 명목 관측) | 동일 R11 실행본과 고정 조건 비교 및 독립 미관측 데이터에서 검증. 기존 6개 경계 실패도 보고. 전계/소자 법칙 최초성 주장 금지. |
| H2. 곡선 개선이 실용적 knob 변화 예측을 개선한다 | 제공 고정 206 secant에서 기존 B_RBF 대비 Ioff 변화 오차 81.83%, Ieff 변화 오차 38.18% 감소. 모두 이미 방향 부호 일치. 1,200 인공 n/p쌍 timing proxy 38.3% 개선이나 Top5 25/25 포화. [증거](research/DOT_TASK2_TASK4_OBSERVED_AND_NONLINEAR_2026_12_26.md) | **변화량 정밀도 개선 확인, 선택 이득 미입증** | 같은 누설의 실제 matched FO3 정답 또는 더 촘촘한 관측 전류·용량이 있어야 개선 실익 구분. 인공 쌍은 실제 회로가 아니다. |
| H3. 기하 분산을 제외한 잔차 AVT가 변동 예측에 적합하다 | 동일 160×40 held 그룹에서 naive total+geom MARE16.60%→residual+geom9.30%. 단순 직접, 형상 AVT, auxiliary, nonlinear QMC, 표본 보정 모두 유효한 추가 개선 미달. 40개 정규 표본 oracle MARE 참고 9.35%, 순위 재현55.54%. [증거](research/DOT_TASK3_VARIANCE_DECISION_2026_12_26.md) | **제공 marginal 산포에서 중복 분산 방지 효과 확인** | 더 큰 독립 그룹 표본 또는 채점 sigma 정의 확보. MARE만 최적화하는 하향 보정 금지. 회로의 공동 변동 검증은 별개다. |
| H4. 입력 지원·위험 여유 우선이면 안전한 최적 INV를 찾는다 | 새 16 고정설계에서 QMC stress 모두 통과, nonlinear helper 256k 모델 draw에서 raw all16 통과, reference 대비 보수적 모델 내 4.01% 개선, 기존 speed guard 0. 사람·모델의 실제 안전 보증 없음. [증거](research/DOT_TASK2_TASK4_OBSERVED_AND_NONLINEAR_2026_12_26.md) | **모델 내 보수 대안 확보, 속도/독립 안전 동시 개선 미입증** | 낮은 기생용량을 유지하면서 낮은 게이트 전압의 유효 구동전류를 회복할 수 있는가? 아래 H4a 참조. |
| H4a. 낮은 Vg 구동력 저하가 안전 후보의 속도 병목이다 | 16 대비 기준 모델 CL −7.62%, n/p Ieff −9.34/−6.74%, half-gate full-drain 비율 .672/.705. 가상 both-drive 기준 대체로 2개만 speed guard 통과. 기존 speed-first5는 기하 박스 안의 risk만으로 stress 초과. [증거](research/DOT_TASK2_TASK4_OBSERVED_AND_NONLINEAR_2026_12_26.md) | **모델 내 원인 가설, 대회 가치 큰 후보** | 제공 실제 I–V 관측에서 저Vg 전류/고Vg 전류 비율과 누설 사이의 trade-off를 입력-only 고정 secants로 확인. 같은 저누설을 유지하는 물리 허용 knob 방향이 있는지 먼저 검증; 별도 held 관측에서 방향 및 실제 수치가 일치해야 모델 회로 재검증. 동일 width/spacer/support 반복 최적화 금지. |
| H5. SRAM 쓰기 마진 실패는 비선형 결합 변동에서 발생한다 | 5개 FD 통과 후보 nonlinear 모델 MC 모두 strict 및 4seed raw 탈락. 추가 분산 중 vw 97.76%, geometry×Vt 56.83%, PG×PU 62.31%. PG r=1 교차 3.97%에 선형 잔차 제곱72.14% 집중. [증거](research/DOT_SRAM_WRITE_NODE_CURVATURE_2026_12_26.md) | **재현된 모델 내부 진단, 인과/실측 아님** | PG·PU 역할별 허용 knob만 사용. 기존 PG 폭 최대/PU 최소라 동일 면적 직접 폭 레버 제한. 독립 소자 변동·회로 정답으로 실제 쓰기 마진 원인 검증. |
| H6. SRAM 입력 영역 이탈 감소만으로 safety가 개선된다 | 동일 면적 PU 폭 증가 시 폭 이탈75.20→1.28%이나 WM6 −36.85/−86.21mV(잔차 AVT nonlinear), raw/strict0/120. 기하 보상 교환도 NN 지원 손실. [증거](research/DOT_SRAM_WIDTH_NONLINEAR_2026_12_26.md) | **테스트한 범위에서 기각** | 지원도 단독을 최적화 목표로 쓰지 않음. 원래 마진·전류·면적 모두 명시. |
| H7. WAC 저항·용량 기전 제한이 유용하다 | 제한형 WAC 예측은 직접/전체잔차 대비 경계 전류 개선; 53 근접 관측 쌍 순위 proxy 51/53(전체),50/53(제한), 합의 49/50. 같은 형상별 깊이 정답과 실제 FO3 optimum 미관측. [증거](research/DOT_WAC_DECISION_VALIDATION_2026_12_26.md) | **소자 관측 proxy 개선, 깊이 최적성 미식별** | 고정 15 context의 실제 paired depth FO3와 R4 원본 확보. Ion-only 또는 자기 모델 regret를 실제 score로 쓰지 않는다. |

## 2. 기각됐지만 버리지 않는 실험
- 직접 Vt0 로그 학습, Ioff/Ion 이중 끝점 보정, 중간 bias anchor, Cgg projection, 거리 기반 taper는 지정 gate 미달. H1의 비교군·실패로 유지.
- Task2 Tsh는 정확한 수치 해법이 52–57µV 범위 밖이나, 관측 오차 민감도를 가정하면 5/5 경계 포함. 실제 근 위치를 단정하지 않고 기존 HOLD 유지.
- Task3 direct total, bounded shared residual, extra QMC, MARE sample bias, auxiliary cross moments는 모두 저장; 좋은 집계 지표를 골라 채택하지 않음.
- Task4 support-only, width split(가상 최대1.23% vs 필요9.58–11.53%), 제한 spacer-only 개선은 strict 속도 동시 통과 부족; 동일 방법 반복 금지.
- Task5 고정면적 PU 확대 및 공통 logN 증가 실패, 악화량과 원인 분해 보존. 실제 데이터에서 직접 반박 또는 새로운 가설 없이 재탐색하지 않음.

## 3. 다음 실행에 적용할 실험 산출 계약
- 실험 시작 전에 가설 ID, 고정 비교군, 데이터 split, 단위·지표, 예상 관측 변화, 실패/중단 기준을 LOCK으로 기록한다.
- 종료 후 **수치 결과/부정 결과/원인 분해/새 가설/다음 구별 가능한 검증** 모두 기록한다. 기존 값과 새 값, 허용한 변화, 적용 범위를 명시한다.
- 실제 제공 관측, 학습 모형 계산, 모델 MC(동일 모델 재표집), 가상 counterfactual, 독립 실제 회로 평가를 표준 라벨로 구분한다.
- 공개 main에는 소스·잠금·집계·재현 보고서만 기록한다. 제공 원자료, 후보 좌표 및 CSV, 원시 MC, 가중치와 식별정보는 비공개로 보존한다. 과거 결과를 덮어쓰지 않고 연결한다.
- 반복 과학적 질문에 실질적인 답이 없는 경우에는 왜 no-go인지 수치로 보존하고, 실제 scorer-compatible 평가/정확 R11/R19/R4 자료 확보 및 실용 검증 계획에 우선순위를 둔다.


## 4. H4a 후속 검증과 새 가설 H4b (02:03 KST)
[H4a 저게이트 구동전류 개선과 관측 증거 한계](research/DOT_H4A_LOW_GATE_DRIVE_2026_12_26.md). 206개 기존 관측 방향의 동시 Pareto 1개/반대0; 근사 등누설 조건의 504/512 입력쌍 중 각7개(더 엄격하면 각3)밖에 없고, 위험 우선 16개 앵커 주변 독립 방향쌍0. 132개 모델 동일 누설 국소 미분과 18개 가상의 방향 모두 10% 유효 drive + load 비증가 미충족. 모델 가상 CP 분해에서 저게이트 전류 손실의 85.5~91.1%가 전기장/문턱/기울기 계열로 귀속. H4a는 모델 병목 진단으로 유지하되 단일 허용 knob의 실용적 실현은 **검증되지 않음**.

**H4b (신규 가설)**: 같게 맞춘 단일 소자 Ioff와 K/Rs에서 n(SS)을 낮추면 저게이트 drive가 상승하는 compact-law 조건부 결과를 발견했다. 실제 허용 형상 변경은 여러 CP를 동시에 바꾸므로 실현 가능성은 미확인. Tsh 감소의 관측 SS/전류 반응과 조건부 근거를 확인하고, 독립 matched nominal I–V/FO3 평가가 있을 때만 기존 동일 누설·전류·부하·p99 guard로 별도 실험. 상반된 양쪽 polarity 결과, 전류/면적 악화 또는 자료 부재면 채택하지 않음. 동일 proxy sweep을 반복하지 않는다. 원자료/코드/집계 및 실패 근거 연결을 유지한다.


## 5. H4b 검증과 남은 공학적 문제 (02:08 KST)
[H4b 동일 누설 SS·전류·전체지연 상충 검증](research/DOT_H4B_MATCHED_LEAK_ELECTROSTATICS_2026_12_26.md): 동일 Ioff·K/Rs의 CP 가상 n−1 10/20% 감소는 half-gate 전류를 ~10.7/22.5% 회복하지만 Ieff 및 optimistic delay는 ~1.8/3.5%만 개선하여 speed0. ideal n=1은 비실현 counterfactual이다. 제공 관측에서도 Lg↑/Tsh↓ SS 감소는 양극성 재현, K·drive 손실 동반. 고정 합법 Tsh−.5nm 공통 누설 동일화에서 저게이트 +9.57%, 고게이트−1.51%, K−4.7%, Ieff−.91%, delay+1.08%로 **H4b 조건부 관계는 지지하되 이 허용 레버로 전체 목표 개선은 기각**. 실제 OOF 관련 바이어스 예측은 n/p 75/77%, 고Vth·얇은 Tsh 75/85% 상대 개선으로 긍정 결과 보존. 다음 질문: electrostatics 개선과 transport/high-gate 보존을 동시에 실현할 합법 물리 레버를 독립 matched 평가로 식별할 수 있는가? 같은 knob 또는 proxy 재탐색 대신 독립 검증 프로토콜, 원래 모델·후보 archive, 연구계획 정리 우선. 실제 회로·공식 점수 미검증.


## 6. H4c 검증 및 실제 의사결정에 가까운 모델 증거 (02:14 KST)
[H4c 전류 보완 결합과 고정 speed-first 후보 비선형 검증](research/DOT_H4C_TRANSPORT_COMPENSATION_AND_PORTFOLIO_2026_12_26.md): **H4c**(Tsh 감소의 electrostatics 이득을 logN 증가로 transport 보완)는 4-arm 동결 비교에서 일부 상쇄 확인(저항 감소 및 interaction 약+0.121×100ln Ieff), 그러나 joint 평균 Ieff−.189% 및 p99 proxy+.790%로 속도 목표 미달. 직접 관측 근접 조합 n19/p9 표본, 지원 부족 및 n Pareto0. Virtual transport 회복도 speed0. **시험한 조합 기각**, 동일 knob 대리탐색 중단.

**H4d (포트폴리오 검증)**: 기존 속도 우선 5개를 새 설계 생성 없이 정확한 nonlinear helper로 평가한 결과 같은 고정 1개가 raw 누설과 기존 speed guard 모두 2모델·4seed 전체에서 수치 통과하며 최소 model-reference 지연 감소16.266%. 그러나 이전 조건부 stress와 empirical stress all-seed0, 실제 독립 안전·공식 점수 미검증. 기존 16 보수 후보는 raw all16·speed0, 최대 보수 개선4.01%. 실용적 이득 후보와 불확실성을 함께 남겼고, 다음은 실제 evaluator 또는 원본 자료의 동일 조건에서 그 고정 안을 검증하는 것. 사용자 승인 없이 strict guard 완화/후보 승격 금지. 이미 기록된 음성 결과의 반복 대신 연구계획 및 재현 검증 준비를 선행한다.


## 7. H4d 독립 모델 난수 재검증 (02:20 KST)
[H4d 고정 우선 후보의 신규 난수·독립 QMC·지원도 검증](research/DOT_PRIORITY_CANDIDATE_HOLDOUT_2026_12_26.md): 이전 모델 결과로 선택된 유일 1개를 고정하고 새 8개 시드에서 재검증. 같은 후보 raw 3nA+기존 speed guard 2모델·8seed 모두 통과, worst paired model-reference 지연 감소16.299%; 실제 독립 회로 기준 아님. 고정 모델 raw 비율.2375%, simultaneous upper .3393%, stress .756/.763%로 내부 .1091% 미달. 독립 QMC .315% raw, .79% stress, 통합 p99~2.05nA. 가상 +20% 누설에서도 raw 수치 통과. 그러나 box exit71.6%, both-role near44%, 실제 근접 관측 n0/p2, 같은 입력 관측 없음. **강한 모델 raw/속도 결과 보존, 강화 기준과 실제 안전/공식 점수 미입증.** 따라서 모델 재표집 자체는 종료, 동결 비공개 입력·후속 평가계약으로 독립 실제 참값을 확보해야 함. 사용자 승인 없이 후보 채택/guard 완화 없음.


## 8. 독립 평가 접근 및 산출물 재현 (02:35 KST)
[공식 접근·실용 handoff 검증](research/DOT_EVALUATOR_AND_REPRO_READINESS_2026_12_26.md): 반도체 정답 생성기 비공개(재료 분과 scorer와 구분), 현재 정당한 독립 scorer 경로 미발견. 9개 ZIP CRC 확인, 3개 Task1 600×70 및 B Task3 40×4 모두 fresh byte parity. 기존 정확 R11/R19/R4 원본은 범위 내 미발견. 독립 실제 데이터가 오면 이미 고정한 후보/참조 각 n/p 3 exact-bias current 총 12점 및 같은 draw bank의 unrounded delay/leak 및 지원 flag로 오차 진단; 실제 결과 없음. 5쪽 비공개 검토용 예선 초안 렌더링, 공식 HWPX·자격·자원 필드 추가 필요. 선행연구에서 잔차·uncertainty screening 기전 이미 존재, 일반 최초성 주장하지 않음. 신규 proxy 실험이나 후보 변경 없음; 실용성과 재현성의 준비 단계 완료, guard 유지.


## 9. 동결 산출물 복원 및 공식 양식 확보 (03:06 KST)
[검증·재현 증거](research/DOT_TASK123_FROZEN_DELIVERY_AND_TEMPLATE_2026_12_26.md): 새로운 모델/MC 대신 Task2 3개 고정 진단 7×7(기존 exact, 독립 max4.73e−12pp, Tsh HOLD), Task3 고정 checkpoint + 훈련 MC 보정 40×4 두 대안(독립 max6.94e−18, B replay byte-identical). **새 실험적 진단**: 고정 80 training group leave-one coefficient 최대 sigma 변화 .575/.809% n/p, 모델 교체 차이 평균 .134/.222%; 실제 예측 오차/독립 공식 점수 아님. 기존 Task3 유지. 일반 구조검증기16/16, 세 가족 각각 1–3 형식 통과·4–6 미완성. 원본 공식 익명 19필드 HWPX 확보, 비공개 원본 보존 및 양식 맞춤 작업; 이름·소속·연락처 기재 금지, 팀 정보/자원 미확정. 검증용 비공개 가족별 산출물 및 별도 진단 기록 유지, 기존 guard/선택 그대로.

공식 HWPX 편집용 비공개 초안 생성: 19필드/8표/ZIP/XML 구조 독립 검증 통과, 팀명·역할·자원 미확정, 개인정보 배제. 한컴 native 렌더 불가로 본문 5쪽은 아직 확인 필요. 원본·초안·텍스트 대안 별도 제공, 제출 아님.


## 10. 명목 실제 제공 관측에서의 설계 영향과 저게이트 비가산성 (03:36 KST)
[직접 관측 기전 검증](research/DOT_OBSERVED_DESIGN_FACTORS_AND_RC_2026_12_26.md): 2400개 nominal 제공 합성 관측에 사전 고정 global·partial·strata·2×2·noisy CP 기생분해. broad Vth0가 누설/구동/문턱, W가 Cgg dominant; 공식 7 knob Vth0 보상 제외/W 포함. 지원된 상대 reference 16/16 top3, 너무 좁은 그룹 abstain. 저게이트 Lg 영향 고Vth0 조건 2.28–2.49배, 조건별 robust top 역전 없음. 40개 interaction 중 양극성 Lg×Vth0 및 Tsh×Vth0 저게이트 4개만 가족보정·material 통과, 36미달. 기생 CP Tsp의 저항↑·용량↓, W 저항↓·용량↑ 관측 분해(38개 legal stable); noisy CP·관측 그룹 비인과 구분. 공식 지정 문제 p4–5의 단계별 동일 예측모델과 knob 기생 R/C 해석 요구 확인. **H4e: 설명 단계 지지, 회로 최적화/실제 독립 평가 gate 미통과.** 같은 proxy knob 재탐색 금지, 이미 동결 후보의 실제 독립 12 bias current / C_L / FO3와 기존 원본 우선. 동일 checkpoint downstream 실행은 향후 provenance 검증 대상; guard 유지. OOF raw 행별 보존 부재로 ranking model fidelity 분석 STOP. 선행연구 일반 변수 중요도/최적화 최초성 없음.


## 11. 동일 동결 모델 단계 검증과 관측 R/C 교란 보정 (03:44 KST)
[동일 checkpoint 및 조정 실험](research/DOT_CANONICAL_STAGE_REUSE_AND_ADJUSTED_RC_2026_12_26.md): 고정 Task2 3개 7×7 **checkpoint-only** exact live arrays pre/post·no-fit, 새 독립 건식 재현 old checkpoint CSV byte-identical; Tsh nominal HOLD 6/7 유지. 21 fixed same-leak 모델 산술에서 load term 5/7, reciprocal-drive 2/7, load/drive 반대 5–6/7; 개별 기생성분은 고정 share 구조 의존. 실제 관측 noisy CP의 8입력 선형 조정에서 전 quartile과 material72/72 방향 동일, 16/16 supported top3 stable, Tsp, W, Tis, ksp 기전 관측 지지; 비인과, exact-reference 미지원. **H4f 설명 개선 및 동일모델 계보 검증 지지, 실제 성능 미확인.** Task4 nominal arrays106/106 + metric56/56 exact, CP108/120 strict HOLD(배열 메모리 배치 재현); Task5 기존5 nominal parity, MC 재실행/변경 없음; Task6 WAC 112/112 metric +56/56 gate exact, 별도 고정 depth residual, R4 미복구. 20/20 단계 guard, private 동일 offset Task1–3 대안 패키지. 원 후보/모델 및 guard 미변경, 공식 점수·실제 수율 주장 없음, 동일 proxy STOP 유지.


## 12. H4g: 총량을 보존하는 기생 구성비 설명 (04:03 KST)
[설명용 head 검증](research/DOT_EXPLANATION_COMPOSITION_HEAD_2026_12_26.md): train-only ALR geometry+fixed Ridge, 기존 5fold actual supplied noisy nominal 2400 held; MAF90.43–91.76% 감소, all4/all20. 16 기존 경계뷰 2793 memberships all8 pooled/all32, 최고 성능 선택 없음, C에서 선형이 약간 우세. 조건부 true-held total contrast 3.429→.065pp, sign245/287→287/287, dominant84/136→136/136, independent parity max6.44e−15. **보조 설명 gate 통과**, IV/CV/Rs/Cside 총량/후보/guard 그대로. R5 per-point 동일 총량의 불변 및 4 비식별 방향; WAC componentwise depth 보정은 예외이므로 기존 WAC held 관측에서 별도 고정 이전 검증 가능. 방금 결과를 WAC 실제 gain/optimal regret으로 해석 금지. 단순한 ALR 최초성 주장 안함.


## 13. H4h: 설명 구성비가 WAC 관측 전이에 미치는 영향 (04:09 KST)
[WAC 잠금 전이 검증](research/DOT_WAC_COMPOSITION_ANCHOR_TRANSFER_2026_12_26.md): 같은 frozen nominal 총량, 새 geometry share head만 변화+같은 WAC 8fold residual refit. 3200/3200 anchor sums exact, zero-depth rel4.11e−15, no overlap. 실제 제공 held Ion MARE depth4 −40.42%(0.183873→0.109549%), hash4 −79.26%(0.247543→0.051329%), all8 개선. Ioff 5/8 미세 악화·꼬리8/24 fail→G1 fail, G2 56/56+40/40 pass, strong direct controls G3 9/12+42/48 fail. 독립 288 fields max3.8e−16, controls 388+144 exact; 선택 미채택. 1280 same held computational attribution: Rs share term +2.532%, refit−2.390%, net+.142; Cside +1.916−1.825→+.092; 반대항944/790. 개선 설명과 실제 FO3/최적 깊이 미식별 구분. H4h 관측 Ion 전이는 지지, 공식 실용 gate 기각. 반복 동일 share-to-WAC 탐색 종료, 독립 evaluator/기존 R4/R11/R19 필요. 새 설계/후보 없음.


## 14. H4i: 고정 보류 예측의 정량·정성 관측 해석 fidelity (04:15 KST)
[보류 예측 해석 검증](research/DOT_HELD_PREDICTION_EXPLANATION_FIDELITY_2026_12_26.md): 기존 네 arm Task1 고정 OOF 2400행 정확 재현 308/308 floats·1154/1154 nonfloat, private endpoint 정렬 및 이전 22/22 leak/count 검증 일치(이전 raw 예측은 미보존). 실제 global/adjusted/strata/2×2와 paired prediction 비교. Global rho −46.9%, adjusted −76.1% error, 두 arm qualitative top/sign/material 그대로. 144 slope −83.6%·contrast −81.3%, 일부 n-Cgg 미세 악화로 all-group 5/7 fail. 40 interactions −74.78%, material4 −88.85%, 둘 다 모든 4 material 및36 negatives 동일, 9/40 worsened. 기존 본문 해석의 수치 정확도만 개선, new decision/causal same-leak/real FO3 미입증. H4i 부분 지지·strict screen 미달, 동일 관측 연관성 반복 금지. 기존 모델/후보/guard 유지, private rows no publish.


## 15. 예선 근거 통합 및 실험 재개 조건 (04:30 KST)
[검토 기록](research/DOT_PRELIM_EVIDENCE_CONSOLIDATION_2026_12_26.md): 신규 실험이 아니라 검증된 H4g/h/i의 실용성·정성 결과 및 실패를 공식 양식에 통합. 독립 검토에서 현 자료만으로 기존 결정을 바꿀 새 실험 미발견. 기존 STOP·HOLD 유지, R11/R19/R4 또는 허용된 독립 평가 자료 확보 후 실험 재개. 공식 5쪽 native 확인 및 팀/자원 확정 필요. 비공개 초안·원자료 미공개.


## 16. H5a–c: 실제 역할 제약·쓰기 마진 feasibility 진단
[보고서](research/DOT_SRAM_FEASIBILITY_HEADROOM_AND_OBSERVED_DOPING_2026_12_26.md): 고정5×3mode×4seed PG-only 변화 180 calls, 독립540/540 bitwise. 1.25% raw 두 residual 5/5 all4, naive 0, 0% all12 raw2/5 strict0. 기존 area≥2.5% guard 유지. Role-matched lower-logN n8/p4 지원 부족, broad 관측 방향만 지지, FD 미실행. Covariance-free WM held MAE−32.68% but strict/raw false passes12→16/18→20, FAIL. 실용성 결과와 반례 보존; 신규 후보/채택/공식 점수 없음.


## 17. H5d: finite-tape nonlinear rejection enclosure
[보고서](research/DOT_SRAM_NONLINEAR_REJECTION_ENCLOSURE_2026_12_26.md): prior five 60 exact model tapes, nested root k8/10/12 strict29/59/60, raw19/42/51; no false rejection, raw unresolved9 exact fallback. Per-call median wall−49.67%, ids56/133, practical gate PASS on prior known failure tapes. No acceptance shortcut, independent audit and bounds. New fixed-pool FD false-negative test separately prelocked, no new geometry or candidate promotion.


## 18. H5e: 기존 FD 누락 설계의 직접 nonlinear 검증
[보고서](research/DOT_SRAM_FIXED_POOL_NONLINEAR_RECHECK_2026_12_26.md): 기존282 법적 설계/259 지원, archive FD parity exact, 259×256 pilot strict1(기존 FD pass), raw6. direct FD reject6/FD comparator6/union11 fixed. 독립 fresh 44×2000 full-residual strict0 raw2, all-four zero, no adverse calls; 154304 modeled memberships plus14100 deterministic reconstruction. No new strict false-negative recovery on selected candidates. JSON serialization repaired from stored scores only, independent recount exact. HOLD, 같은 pool 반복 STOP, no new design/adoption or physical claims.


## 19. H5f: score-facing raw 면적 중간 구간 (기존 guard 유지)
[보고서](research/DOT_SRAM_SCORE_FACING_INTERMEDIATE_AREA_2026_12_26.md): 사용자 성능 중심 검토. 원래 5 controls, PG-only 6 levels, 360 valid×2000, all legal/support. Preferred full residual+p95 raw-all8 area1.25/1.5/1.75/2/2.25/2.5%→5/5/4/2/0/0, strict preferred0 at intermediates, all-mode raw/strict0. 2% 잠재 conditional model evidence, actual score unknown; naive stress 별도 유지, 기존 ≥2.5% strict guard0. Independent recount 360 fixed tape and metrics, no new width search/adoption. Separate fixed portfolio for confirmation.


## 20. H5g: provisional score-first max-area portfolio HOLD
[보고서](research/DOT_SRAM_SCORE_FACING_PORTFOLIO_CONFIRMATION_2026_12_26.md): existing30 only, one per distinct geometry, 5 frozen, 1.5/1.75/2% counts1/2/2, fresh4×3mode×2000 valid60/120k. Residual best2% all4, p95 best2/0/2/2% (one tape all five fail), primary all8 zero, old strict all mode and area zero, no candidate adoption. One distinct prelocked lower-area reserve policy confirmation, no further width dialing.


## 21. H5h: reserve 정책 model-only efficacy
[보고서](research/DOT_SRAM_SCORE_FACING_RESERVE_POLICY_2026_12_26.md): 이전30행에만 근거하여 1.25/1.5% reserve 두 distinct geometry, 나머지 old max-area, fresh4×3×union7 ×2000=168k valid. Primary any-feasible2/4→4/4, best max0/2/2/0%, reserve1.5/1.75/1.75/1.5%, all8 fixed0→2. Naive/old strict0. Prelocked comparative diagnostic PASS; no official/physical or candidate promotion; STOP this family.


## 22. H4j/k: score-facing headroom ladder & existing pool diversity
[보고서](research/DOT_LOGIC_SCORE_FACING_P99_AND_PORTFOLIO_2026_12_26.md): 2 fixed geometry +5 targets each+anchors, 104 helper/208k fresh modeled memberships, serialization repair same-tape replay only; all12 raw8/8, old strict0; priority worst gain16.1674→18.2938% at2.55 with hypothetical multiplier pass2/8, supported conservative2.2 gain12.8248%, F1/F2 8/8 but tiny excess margin. Existing256 pool separate root target2.3/2.4, 5 distinct fixed portfolio, 96k fresh helper memberships, raw all5 across8, target1/5 only old lead; worst gain+.1735pp and no added coverage, old strict0. Model-relative tradeoff; no guard relaxation or official score. No identical sweep restart.

## 23. H4j/k + H5h: archived scenario slack and usable handoff
[보고서](research/DOT_SCORE_FACING_PORTFOLIO_SLACK_AND_HANDOFF_2026_12_26.md): 기존 고정 동일 tape만 재집계, 새 model/MC 0. H4j priority best-of-five raw/F1/F2 worst modeled gain 18.2938/17.5772/16.8929%, H4k disjoint 16.3612%; H5h reserve +7.0058mV vs max −.9541mV common margin-loss ceiling, 가상 −4mV/−1µA 4/4 vs 1/4. Deterministic hypothetical sensitivity only. 3 Task4 and 1 Task5 private alternative exports, exact 5×12/5×14, 165+65 float fields independently verified, 16+10 tests, 23 input union roundtrip. Old strict0, no candidate adoption, Task6 unavailable; same-family sweep STOP.

## 24. Five distinct practical follow-ups, post-handoff
[보고서](research/DOT_FRESH_SCORE_MECHANISMS_AND_DECISION_LIMITS_2026_12_26.md): (H5i) one fixed equal-area PD−1nm, 60 calls/120k same archived tapes, raw gains2/loss0, slack+0.565mV vs +2 gate FAIL, old strict0. (OOF support) 2,400 actual provided nominal observations high missed35→10/243, mean width grows ~2%, gate4/5 FAIL. (WAC fit committee) old recipe 25 combinations/15×21, prior56/56, worst-mean regret .03678→.04607%, FAIL. (WAC dose) actual 1,600 rows, adjusted observed Ion +6.29/+6.89%, Rs down~24%, Cside up~17%, all4 Ioff OOF worse/poor overlap FAIL. (Task3 alignment) 6,400 observed, 1,999 permutations each, all signed/spectral gates0, held all R² negative. Independent verification recorded, no actual score/physics claims or adoption; all five STOP unless substantive new evidence.

## 25. Constrained Pareto adaptive search vs fixed Sobol and exact slot portfolio
[보고서](research/DOT_PARETO_CONSTRAINED_OPTIMIZATION_2026_12_26.md): archived fronts H4j8/12 (3/8 grid scalarization), H5h6/7 (raw2/7). Task4 budget128 each/common32, 224 actual screening, raw feasible21→64/front13→30 but proxy gains 17.216 same, F2 gate FAIL; no holdout. Task5 budget64 each common16, pilot area1.601→2.454% but feasible3→1/HV .563→.366. 120 fresh calls/240k draws both0/4, all 40 joint WM6 fail; HOLD_STOP. Static H5f 288 sets/5 front, H5h coverage3/5 only; H4j retrospective F2 3→4/4 while raw worst decreases. Independent audits pass; no hidden score, guard change or adoption. New low-fidelity matched-prefix diagnostic only, no same geometry/target sweep.

## 26. Nested MC fidelity before adaptive budget allocation
[보고서](research/dot_followup_20261226/sram_nested_fidelity/sram_pareto_fidelity_audit_20261226/REPORT.md): 15 frozen rows ×4 previously used banks ×2 preferred modes=120 exact helper replays/240k repeated modeled memberships; no new draws/seeds. 60 candidate-tape pairs, full positive13, prefix256 FP5/FN1,512 FP2/FN1,1024 FP2/FN2; WM6 MAE11.54/4.87/2.55mV. Seven fixed blocks 420 memberships FP31/FN22, reserve agreement67.9%, all failure modes WM6. Prefix not original API 256 (RNG sequence); full bank empirical reference not ground truth. Static1003 checks. No threshold/guard change or selection; distinct prelocked budget-racing experiment next.

## 27. Fixed-union multi-fidelity racing vs uniform
[보고서](research/dot_followup_20261226/sram_pareto_budget_racing/REPORT.md): exact112 old rows, fresh common 2000 bank224 helper/448k. Counterfactual per-mode57,344 uniform vs57,008 racing, prefix-only selection verified. All112 WM6 fail; read2/RM0, selected five identical, both raw0, gate false, no held. Original interrupted ≥192 calls unavailable, deterministic same-plan checkpointed retry, actual≥416/832k. 224 bindings +74 static checks. No new candidate or model fit, old strict maintained. Next distinct hypothesis is exact known reserve warm-start small trust region versus equal budget comparator; not repeated broad-local randomized initialization.

## 28. Exact known reserve warm-start full-fidelity trust-region search
[보고서](research/dot_followup_20261226/sram_warm_trust_pareto/REPORT.md): old H5h exact5+3 shared proposals, ±3% knob span/±.5nm widths, matched32 accepted each; 224 actual helper/448k 2 fresh tapes×2 preferred modes. Common6/8 all4 raw, exact old5 raw now. Sobol14→Pareto27 feasible, front11→25, HV falls .93270→.92405; selected five each5/5 fixed all4; best area1.776895→1.819396%, +.042501pp vs .25 gate; comparable slack .518→.188, old anchor comparator absent. Old strict+area preferred0, naive unknown, held not run. Independent 224 ordered receipts, 192 support, 101 arithmetic, 8 HV checks pass. HOLD_DEVELOPMENT_STOP, no adoption, no actual final score or same-family sweep.

## 29. Constraint-directed search and modern model challenger
[보고서](research/DOT_MODERN_AI_AND_CONSTRAINT_CONTINUATION_2026_12_26.md): Task4 exact conditional root+LP dev32 calls/arm, fresh32 helper/64k, min paired speed +.453pp vs Sobol but F2/raw stress gate fails; old strict0. SRAM local LP124/248k, +.109pp<.25, full fraction WM6−.095mV, no held. Actual role observation support14/14 joint0; archived Pareto ambition strata diagnostic. Independent1,208 checks. Official TabM0.0.3 fixed WAC residual actual labels, pooled Ion/Ioff fails vs restricted, 47/72 cell gates, baseline parity0, no broad inferiority claim. Five nominal implicit-grad rows150/150. User asks diverse train settings/loss, nested selection and physical endpoint loss separately prelocked; no extra simulator labels, no candidate changes.

## 30. H5j: 5개 중 최고점 방식에 맞춘 SRAM 칸 배분 (제안, 확인 전)
[보고서](research/DOT_SRAM_SLOT_VALUE_2026_12_26.md): 모든 후보에 추정 AVT와 95% AVT 동시 통과를 요구한 기준, 비용 없는 교체에 +.25%p 이득을 요구한 기준이 최고점 채점과 맞지 않는다는 가설. 공개 집계로 다섯 형상의 WM6를 복원(120/132 통과 개수 일치, 별도 시드 RMS 1.13mV)하고 24개 시드의 흔들림 3.3mV와 AVT 2.6% 오차를 반영. 1.5% 하나·1.75%를 2.25%·2.5%로 바꾸면 기대 절감률 1.98→2.37%, 7개 가정 모두 개선, 48경우 중 악화 0, 전부 탈락 확률 차이 .4%p 이하. **판정: 제안.** 반증 기준은 새 시나리오 64개에서 평균 이득 .10%p 미만, 또는 2.5% 행 통과율이 예측 69.7%에서 표준오차 3배 이상 이탈. [실행 전 고정 계획](research/dot_followup_20261226/sram_slot_value_20261226/LOCK.md).

**H5k (다음 레버, 미검증)**: 읽기 마진 40mV 이상의 여유를 PD 폭 축소로 쓰기 마진에 옮긴다. H5i의 −1nm는 WM6 +.51mV/RM6 −3.5mV/전류 −.87µA, 면적 동일. −5nm에서 +2.5mV가 유지되면 2.75% 칸이 열린다. 같은 확인 실험의 탐색용 행으로만 측정하고 채택 판단과 분리한다.

## 31. H6: 숨은 시뮬레이터의 물리식 복원과 파레토 재탐색 (진행 중)
[진행 기록](research/DOT_PHYSICS_LAW_DISCOVERY_2026_12_26.md). **H6a 채택:** 곡선은 무잡음(잔차 6e-6). **H6b 채택:** 소자 모델은 짧은 물리식(2,400개 소자 곡선을 반올림 한계까지 재현). **H6c 채택:** 공식 베이스라인 모의 점수 재현, Task3은 변동 계수 선택에 사용했으므로 독립 증거 아님. **H6e 채택:** 모든 설계 변수를 동시에 최적화하면 Task5 한계는 면적 절감 2.9→3.9%, Task4는 같은 누설에서 지연 개선 +2.7%p. **H6f 채택:** 5칸을 한계선 위에 놓으면 새 시드 기준 기대 최고 성능 Task5 3.75%, Task4 21.7%, 전부 탈락 0%. **H6g 기각:** 성격이 다른 후보로 시드 운을 분산(상관 .993 이상). **H6h 채택:** 범위 밖 변동을 자르지 않음. **H6d 채택:** 회로 방정식을 손실에 넣고 물리 구조를 반영한 PINN은 숨긴 구석에서 99.99점(커널 99.84, 일반 신경망 93.9, 물리 구조 없는 PINN 97.1). 제출에는 찾은 식을 사용.

## 32. H7–H8: 점수 한계의 정체와 SRAM 실제 수율
[기록](research/DOT_LIMIT_AND_REAL_YIELD_2026_12_26.md). **H7a 기각:** Task5 한계 3.88%는 규칙 안의 전역 한계(독립 탐색 3회 일치), 벽은 풀업 최소 폭(1nm 완화 시 6.34%). **H7b 기각:** 채점 조건 직접 최적화 이득 .004%p 이하. **H7c 채택:** 우도와 공개 Task3 베이스라인 점수를 결합해 변동 계수 오차 1.6→.1–.4%. **H7d 중단:** 공식 문제 문서 확인 후 멈춤, 결과 미사용. **H7e 기각:** 칸 재배치 +.01%p, 전부 탈락 .3% 추가. **H8a 채택:** 설계당 2,000회 한도 안에서 쓰기 여유 측정 오차 2.9→.4mV, 다시 고른 후보의 기대값 Task5 3.751%·Task4 21.77%로 동일. **H8b 기각:** 평균−6σ 합격 셀의 실제 쓰기 수율은 4.2σ(실패율 1.1e-5, 3천만 번 중 329번 직접 계수), 같은 면적에서 실패율 39분의 1 설계 존재(공식 도구 288만 번: 28번 대 1번), 기준 셀과 같은 면적에서는 진짜 6σ 가능. **H8c 채택:** 경로 적분으로 이득을 저항·용량·문턱·구동에 정확히 배분(합 오차 1e-7%p, 표만 쓴 독립 분해와 최대 .16%p 차이). **H8d 기각:** 변동 없이 고른 최적은 누설 사양 65% 초과, 맞추면 99% 지연 개선 21.7→6.5%. **H8e 채택:** 저항 이득÷용량 손실 비율로 감싸는 접촉의 이득 유무 99.8% 판정. **H8f 채택:** 소자 10개로 상수 결정, 처음 보는 소자 99.98점(식의 형태는 전체 데이터에서 찾음). 다음: 새 최적화가 아니라 4쪽 해석 보고서와 실행 기록.

## 33. H9: 설계당 2,000회 안에서 확인한 쓰기 여유의 꼬리
[기록](research/DOT_TAIL_WITHIN_BUDGET_2026_12_27.md). 독립 감사(ce3081f)의 지적에 답한 시험이다. **H9a 채택:** 셀 123,156개를 셀마다 탐색·표본·직접 세기 합계 2,000회 이하로 묶어 비교. 합격선 주변 1e-5대 18,365개에서 센 실패 989, 예측 990.8. **H9b 기각(새 발견):** 평균과 σ만 쓰는 기준의 과소평가는 고르지 않다. 설계 공간 전체 1.1–2.8배, 합격선 주변 100–840배. 기준을 향한 최적화가 기준이 못 보는 셀을 고른다. **H9c 채택:** 다섯 칸 간격을 시드 반복 없이 이론값으로 정함. 기대 최고값 Task5 3.73%, Task4 21.81%(이전 간격 3.72%, 21.80%). **H9d 채택:** 보고서 수치를 모두 한도 안에서 재계산, H8과 실패율 15%·지연 .1%p 안팎 일치. 과거 이력의 한도 초과는 남아 있으며 누적 해석은 주최 측 확인 필요.

**독립 감사에 따른 판정 보정 (위 원 보고의 판정은 역사적 기록):** [H8](research/dot_followup_20261226/h8_independent_tail_rule_audit/REPORT.md) / [H9](research/dot_followup_20261227/h9_public_count_audit/REPORT.md). H7a 전역 최적 증명 없음(경험적 탐색 결과), H7c 공개 점수로 조정한 변동 계수의 외부 검증 없음, H8b는 실측 수율 아님. H9a는 선별된 모형 집단의 집계 보정을 지지(개별 셀 검증 아님). H9b는 두 주요 인근 구간에서 직접/Gaussian 건수비 102–121 확인, 실제 통과 셀만의 과소평가·최적화 인과·840배 수치는 HOLD. H9c 동일 계산식 +0.01%p 기록(독립 개선 HOLD). H9d 스크립트 내 재계산 보고, 누적 한도 준수 및 제출안 채택 HOLD. 신규 회로 계산 없이 기존 캐시·장부 확인을 우선한다.

## 34. H10–H11: 합격한 셀의 실제 수준과 비트라인에서 재는 쓰기 여유
[기록](research/DOT_PASS_LEVEL_AND_BIT_LINE_MARGIN_2026_12_27.md). H9 [감사](research/dot_followup_20261227/h9_public_count_audit/REPORT.md)와 [판정 관문](research/dot_followup_20261227/h9_cached_gate/DECISION_GATE.md)에 답한 시험이다. **H10a 기각:** 합격 셀은 6σ에 가깝지 않다. 102,032개, 7,489만 회에서 실패 698번(9.3e-6), 정규분포 계산은 0.025번. **H10b 기각(H9b 원인 설명 철회):** 최적화는 원인이 아니다. 같은 평균/σ와 일함수에서 면적 한계 근처 셀의 실패율은 무작위 합격 셀의 0.22배. **H10c 채택:** 예측은 셀 하나하나에서도 맞는다(포아송 지수 0.985 ± 0.024, 공식 평균/σ는 0.287). **H10d 채택(새 발견):** 같은 실패를 비트라인 전압으로 재면 실제 수준과의 상관 0.26 → 0.99, 치우침 +0.3σ로 일정. 새 표본 불필요. 교과서 EKV 모델 여섯 조건에서도 재현. **H10e 기각:** 공식 여유가 같은 131쌍 모두에서 실패율이 다르다(중앙값 21배). **H11 채택:** 비트라인 5.5σ를 제약에 더하면 면적 0.6%p로 실패율 약 70분의 1. **감사 도구 재확인:** 새 셀 90,323개의 장부를 넣으니 합격·불합격으로 나눈 28개 묶음 모두에서 쓰기 실패 예측이 구간 안에 들었다(합격 셀 48,199개에서 센 245, 예측 255.1). 읽기 실패 예측은 불합격 셀 4개 묶음에서 벗어났다. 모두 모형 안의 결과이며 공식 점수와 제출 후보는 바뀌지 않는다. **공통 비교기:** [몬테카를로 없는 비교기](research/dot_followup_20261227/nominal_circuit_model_compare/README.md)에 비공개 제출안을 넣어 실행했다(물리식과 커널 모델, 표본 0회). 결과는 비교기의 규칙대로 비공개로 보관한다. 같은 실행을 되풀이할 필요는 없다.
