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
