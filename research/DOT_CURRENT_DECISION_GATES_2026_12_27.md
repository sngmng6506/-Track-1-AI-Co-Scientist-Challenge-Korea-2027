# 현재 실용 연구 관문 (2026-12-27)

목표는 실제 과제의 성능과 제약 만족을 개선하는 것이다. 명목 곡선 오차, 모형 내 위험, 공식 숨은 평가 점수를 혼동하지 않는다. 아래는 공개 기록과 범용 판정 도구 인덱스이며 추가 실험 수치나 비공개 자료를 포함하지 않는다.

- [Task3 상대오차 보정의 기존 검증](../dot_followup_20261225/task3_relative_loss_scale/REPORT.md): 40회 관측 기반 상대손실 보정은 이미 조사되었다. 실제 산포의 다른 지표 및 미확인 평가 정의와 충돌하므로 동일 가설 반복 중단.
- [Task4 검증 예산](dot_followup_20261227/practical_decision_validation/README_FINITE_P99.md): 각각 2,000회 이하의 새 고정 설계에 대해 유효한 iid 자료가 있을 때만 적용되는 조건부 판정. 숨은 평가·QMC·실측 안전 보장이 아니다.
- [Task5 H11 공개 frontier의 의미](dot_followup_20261227/practical_decision_validation/PUBLIC_DECISION_EVIDENCE.md): 평균 위험비가 개별 위험 개선을 보장하지 않는다. H10c 회귀 기울기 하나로 절대적 개별 위험 보정을 인증할 수 없으며 H10d 비트라인 근사도 직접 계수보다 낮게 보고된다. 모델 내 결과이며 공식 제약 변경 없음.
- [Task5 5.1σ 사전 고정](dot_followup_20261227/h11_original_shelf_cached/LOCK.md) / [캐시 검증기](dot_followup_20261227/h11_original_shelf_cached/README.md): 정확한 원래 220×200 그룹 및 독립 held 위험과 누적 장부가 없으므로 HOLD. 추후 새 계산 없이 원래 캐시만 검증한다. 단일 최적화 frontier와 그룹 평균을 혼동하지 않는다.
- [Task6 조건부 지연 구간](dot_followup_20261227/practical_decision_validation/README_DEPTH_INTERVAL.md): 검증된 외부 구간이 있어야 하며 제공 단말 전류만으로 실제 FO3 optimum을 인증할 수 없다.
- [일반 실험 절차](dot_followup_20261227/decision_focused_experiments/EXPERIMENT_PROTOCOL.md) / [캐시 기반 비교기](dot_followup_20261227/h9_cached_gate/README_CACHED_DECISION.md): 동일 평가 기록·누적 예산·고정 후보·독립 held 자료를 확인한다. 같은 후보에 대한 반복 평가를 금지하고 원본과 한계를 보존한다.

공식 평가 또는 새로 허용된 독립 관측이 없으면 사전 기각된 가설에 대해 모델/파라미터를 무작정 다시 탐색하지 않는다. 현재 후보 채택 및 공식 점수 개선은 미확인이다.
