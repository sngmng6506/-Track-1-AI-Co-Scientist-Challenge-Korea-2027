# Track 1 · AI Co-Scientist Challenge Korea 2027
[공식 대회 안내](https://aifactory.space/ko/competitions/9332)

## 반도체 분과 연구 기록
물리적 지식을 구조적으로 반영한 소자 예측 모델과 AI 기반 설계 탐색을 비교하고, 공정 변동에 따른 극단 누설 위험 및 쓰기 마진을 검증한다.

- [연구 목표 및 원칙](GOAL.md)
- [실험 → 가설 → 검증 누적 연구 지도](HYPOTHESIS_LEDGER.md)
- [누적 핵심 발견](KEY_FINDINGS.md)
- [연구 로그](RESEARCH_LOG.md)
- [R15 위험–속도 검증](research/ROUND15.md)
- [R16 누설 꼬리 예측](research/ROUND16.md)
- [R17 고검정력 위험 탐색](research/ROUND17.md)
- [R18 과제별 개선 여력 및 모델 일관성](research/ROUND18.md)
- [R19 R11 단계형 모델 통합 검증](research/ROUND19.md)
- [R20 예선 계획서 준비 및 검토](research/ROUND20.md)
- [R21 공동 변동성 가설 검증](research/ROUND21.md)
- [R22 직접 선행연구와 기여 선별](research/ROUND22.md)
- [R23 관측 좌표 절제실험 및 optimizer 검증](research/ROUND23.md)
- [R24 목적함수·gradient 일관성 및 저표본 진단](research/ROUND24.md)
- [R25 데이터·도메인 기반 K 발견](research/ROUND25.md)
- [R26 K 정확도와 I–V 성능의 불일치](research/ROUND26.md)
- [2026-12-25 후속: 전체 표본·설계 frontier·회로 개선 실험](research/DOT_PRACTICAL_PROGRESS_2026_12_25.md)
- [후속 검증 재현 코드와 사전 고정 계획](dot_followup_20261225/README.md)
- [범용 위험 계산 및 소자 합산 수학 코드](src/tail_models.py)
- [5개 중 최고점 방식의 후보 조합 가치 계산 코드](src/portfolio_value.py)
- [같은 쓰기 실패를 셀 안쪽과 비트라인에서 재는 교과서 모델 예제](src/write_margin_rulers.py)

**개발 상태 (2026-12-27):** 예선 단계. `offset_RBF` 계열의 Task1–6 임시 통합본을 비공개로 보관 중이며, 기존 R11/R19/R4 원본은 찾지 못했다. 최신 결과는 [합격한 셀의 실제 수준과 비트라인에서 재는 쓰기 여유 (H10–H11)](research/DOT_PASS_LEVEL_AND_BIT_LINE_MARGIN_2026_12_27.md), [모형 기반 합격선 인근 꼬리 비교 (H9)](research/DOT_TAIL_WITHIN_BUDGET_2026_12_27.md), [모형 기반 탐색 경계와 SRAM 꼬리 (H7–H8)](research/DOT_LIMIT_AND_REAL_YIELD_2026_12_26.md)과 [물리식 발견과 파레토 재탐색 (H6)](research/DOT_PHYSICS_LAW_DISCOVERY_2026_12_26.md)이며, 새 Task1–6 파일을 비공개로 보관한다. 결과는 공개 스타터데이터 및 제공 계산기·학습 모델에 대한 개발용 분석이며 공식 블라인드 점수, 실측 수율, 본선 진출을 주장하지 않는다. H6–H9의 정확한 후보와 누적 계산 장부의 독립 복원 및 제출안 채택은 보류 상태다.

**공개 범위:** 코드·수학 및 연구 기록 일부만 이 저장소에 포함한다. 스타터키트 원본, 학습/평가 원자료, 실제 후보 좌표 및 CSV, 모델 아티팩트, 원시 MC 배열 등은 포함하지 않는다. 논의한 세부 실험의 원본은 별도로 보존되어 있다. 독립적으로 실행 가능한 예제는 `python -m unittest discover -s tests`로 검증할 수 있다 (Python, NumPy, SciPy).

- [2026-12-25 추가 후속: 직접 누설 좌표·물리 역산·선택 오류 분리](research/DOT_PRACTICAL_LEAKAGE_COORDINATE_2026_12_25.md)

- [2026-12-25 추가 후속: 물리적 누설 범위 및 고정 공정변동 검증](research/DOT_BOUNDED_LEAKAGE_COORDINATE_2026_12_25.md)

- [2026-12-25 후속: 속도우선 희귀 누설위험·적분 효율 검증](research/DOT_RARE_LEAKAGE_RISK_2026_12_25.md)

- [2026-12-25 후속: 속도 유지 누설 감소 메커니즘·회로 조건 이전](research/DOT_LOCAL_ISOSPEED_MECHANISMS_2026_12_25.md)

- [2026-12-25 후속: Vth0 경계 검증·동결 모델·Task1/2/3 산출물](research/DOT_VTH_EDGE_AND_DELIVERY_2026_12_25.md)

- [2026-12-25 후속: Top-5 설계 후보·관측 방향 검증·변동 및 SRAM 한계](research/DOT_PRACTICAL_DECISIONS_2026_12_25.md)

- [2026-12-25 후속: 강한 비교군·질의 예산·누설 좌표 혼합 모델](research/DOT_STRONG_BASELINES_AND_LATENT_HYBRID_2026_12_25.md)

- [2026-12-25 후속: 누설 혼합 모델의 회로·변동 전이 및 계산 가속](research/DOT_HYBRID_TRANSFER_2026_12_25.md)

- [경계 검증·고정 후보 위험 안정성 및 안전 제약](research/DOT_BOUNDARY_AND_SAFETY_2026_12_26.md)

- [관측 누설 오차·검증 예산 및 안전 판단 계약](research/DOT_OBSERVED_SAFETY_2026_12_26.md)

- [WAC 깊이 경계·물리 기전 분리 검증](research/DOT_WAC_MECHANISM_TRANSFER_2026_12_26.md)

- [WAC 의사결정 검증·구성량 및 모델 합의 분석](research/DOT_WAC_DECISION_VALIDATION_2026_12_26.md)

- [일함수 기준 문턱전압 잔차 모델 및 전체 검증](research/DOT_THRESHOLD_OFFSET_2026_12_26.md)

- [공식 기준 회로 위험 추정·제약 민감도 검증](research/DOT_REFERENCE_RISK_DIAGNOSTIC_2026_12_26.md)

- [지원 기반 위험 우선 INV 및 SRAM 기전 검증](research/DOT_RISK_FIRST_SRAM_MECHANISMS_2026_12_26.md)

- [지원 기반 SRAM 및 고정 FD 후보 비선형 검증](research/DOT_SRAM_NONLINEAR_VALIDATION_2026_12_26.md)

- [동일 면적 SRAM 폭 변경과 비선형 쓰기노드 분해](research/DOT_SRAM_WIDTH_NONLINEAR_2026_12_26.md)

- [SRAM 쓰기 노드 상호작용·관측 전류 교차점 검증](research/DOT_SRAM_WRITE_NODE_CURVATURE_2026_12_26.md)

- [Task3 제공 관측 산포의 재현성과 실제 개선 여력](research/DOT_TASK3_VARIANCE_DECISION_2026_12_26.md)

- [Task2·Task4 관측 방향성 및 고정 후보 비선형 FO3 검증](research/DOT_TASK2_TASK4_OBSERVED_AND_NONLINEAR_2026_12_26.md)

- [H4a 저게이트 구동전류 개선과 관측 증거 한계](research/DOT_H4A_LOW_GATE_DRIVE_2026_12_26.md)

- [H4b 동일 누설 SS·전류·전체지연 상충 검증](research/DOT_H4B_MATCHED_LEAK_ELECTROSTATICS_2026_12_26.md)

- [H4c 전류 보완 결합과 고정 speed-first 후보 비선형 검증](research/DOT_H4C_TRANSPORT_COMPENSATION_AND_PORTFOLIO_2026_12_26.md)

- [H4d 고정 우선 후보의 신규 난수·독립 QMC·지원도 검증](research/DOT_PRIORITY_CANDIDATE_HOLDOUT_2026_12_26.md)

- [공식 평가 접근·산출물 재현·예선 준비 점검](research/DOT_EVALUATOR_AND_REPRO_READINESS_2026_12_26.md)
- [문턱전압 잔차 및 검증 관련 선행연구](research/DOT_THRESHOLD_PRIMARY_ART_2026_12_26.md)

- [동결 Task1–3 산출물·검증기·공식 예선 양식 확보](research/DOT_TASK123_FROZEN_DELIVERY_AND_TEMPLATE_2026_12_26.md)

- [제공 관측 설계요인·저게이트 상호작용·기생 R/C](research/DOT_OBSERVED_DESIGN_FACTORS_AND_RC_2026_12_26.md)

- [동일 동결모델 단계 재사용과 보정된 관측 R/C](research/DOT_CANONICAL_STAGE_REUSE_AND_ADJUSTED_RC_2026_12_26.md)

- [동결 총량 유지 설명용 R/C 구성비 모델 검증](research/DOT_EXPLANATION_COMPOSITION_HEAD_2026_12_26.md)

- [해석용 구성비 head WAC 직접 관측 전이 검증](research/DOT_WAC_COMPOSITION_ANCHOR_TRANSFER_2026_12_26.md)

- [동결 OOF 예측의 제공 관측 해석 충실도](research/DOT_HELD_PREDICTION_EXPLANATION_FIDELITY_2026_12_26.md)

- [예선 계획서 최신 연구 근거 통합과 다음 실험 관문](research/DOT_PRELIM_EVIDENCE_CONSOLIDATION_2026_12_26.md)

- [SRAM 면적–쓰기 마진 tradeoff, 도핑 관측, 분산 screen 검증](research/DOT_SRAM_FEASIBILITY_HEADROOM_AND_OBSERVED_DOPING_2026_12_26.md)

- [동일 난수 SRAM 비선형 탈락판정 가속 검증](research/DOT_SRAM_NONLINEAR_REJECTION_ENCLOSURE_2026_12_26.md)

- [고정 SRAM pool 비선형 FD 누락 여부 검증](research/DOT_SRAM_FIXED_POOL_NONLINEAR_RECHECK_2026_12_26.md)

- [공식 사양 중심 SRAM 중간 면적 구간·산포 정책 구분](research/DOT_SRAM_SCORE_FACING_INTERMEDIATE_AREA_2026_12_26.md)

- [SRAM score-facing 5개 후보 독립 확인·공통 실패 반례](research/DOT_SRAM_SCORE_FACING_PORTFOLIO_CONFIRMATION_2026_12_26.md)

- [SRAM 면적 여유 포함 reserve portfolio fresh paired 비교](research/DOT_SRAM_SCORE_FACING_RESERVE_POLICY_2026_12_26.md)

- [Task4 점수 중심 누설 여유·고정 pool portfolio fresh 검증](research/DOT_LOGIC_SCORE_FACING_P99_AND_PORTFOLIO_2026_12_26.md)
- [동결 score-facing 후보 오차 여유 및 실용 handoff](research/DOT_SCORE_FACING_PORTFOLIO_SLACK_AND_HANDOFF_2026_12_26.md)
- [새 성능 중심 5가설·결정 한계 검증](research/DOT_FRESH_SCORE_MECHANISMS_AND_DECISION_LIMITS_2026_12_26.md)
- [동일 예산 Pareto 제약 최적화 및 portfolio 검증](research/DOT_PARETO_CONSTRAINED_OPTIMIZATION_2026_12_26.md)
- [SRAM nested Monte Carlo 평가 정밀도 진단](research/dot_followup_20261226/sram_nested_fidelity/sram_pareto_fidelity_audit_20261226/REPORT.md)
- [기존 112 SRAM 후보의 adaptive fidelity budget racing 검증](research/dot_followup_20261226/sram_pareto_budget_racing/REPORT.md)
- [동일 예산 feasible warm-start trust-region Pareto 비교](research/dot_followup_20261226/sram_warm_trust_pareto/REPORT.md)
- [제약 경계 최적화 및 실제 최신 AI TabM 첫 비교](research/DOT_MODERN_AI_AND_CONSTRAINT_CONTINUATION_2026_12_26.md)

- [물리 총량 기반 최신 AI 구조·학습·loss 검증](research/DOT_MODERN_WAC_NESTED_AND_STRUCTURAL_LEARNING_2026_12_26.md)
- [공통 RMS scaling 통제 실험](research/dot_followup_20261226/modern_wac_structural/wac_tabm_total_scale_ablation_20261226/REPORT.md)
- [별도 기하 해시 분할의 재현성](research/dot_followup_20261226/modern_wac_structural/wac_total_newhash_scale_20261226/REPORT.md)
- [공통 RMS 심층·저깊이 구간 실용 분석](research/dot_followup_20261226/modern_wac_structural/wac_scale_practical_panel_audit_20261226/REPORT.md)

- [Task4·5 공식 점수 방식 중심 혼합 후보와 Task6 깊이 결정 검증](research/DOT_SCORE_FACING_REVIEWER_DECISION_REPRIORITIZATION_2026_12_26.md)
- [Task1–6 통합 점검과 누설·마진 여유](research/DOT_INTEGRATED_TASK1_6_FINAL_RISK_REVIEW_2026_12_26.md)
- [공격적 누설 목표·고면적 절감 시험과 미채택 근거](research/DOT_AGGRESSIVE_SCORE_FACING_PORTFOLIO_FINAL_2026_12_26.md)
- [n/p 공동 학습 명목 모델: 5분할](research/dot_followup_20261226/joint_physics/nominal_shared_classical_20261226/REPORT.md), [경계 조건](research/dot_followup_20261226/joint_physics/nominal_shared_classical_stress_20261226/REPORT.md)
- [Task5 후보 5칸을 최고점 1개 방식에 맞게 재배분 (제안)](research/DOT_SRAM_SLOT_VALUE_2026_12_26.md)
- [물리식 발견과 파레토 재탐색 진행 기록 (H6)](research/DOT_PHYSICS_LAW_DISCOVERY_2026_12_26.md)
- [H10–H11: 공식 기준에 합격한 셀은 모형 안에서 4.7σ, 같은 실패를 비트라인에서 재면 평균과 σ가 실제 수준을 맞힌다](research/DOT_PASS_LEVEL_AND_BIT_LINE_MARGIN_2026_12_27.md)
- [H9: 합격선 인근 모형 기반 실패 건수의 Gaussian 과소평가 102–121배(두 주요 구간)](research/DOT_TAIL_WITHIN_BUDGET_2026_12_27.md) · [독립 검산: 통과 셀 분리 및 누적 한도 미확인](research/dot_followup_20261227/h9_public_count_audit/REPORT.md)
- [H7–H8: 모형 기반 탐색 경계와 SRAM 꼬리](research/DOT_LIMIT_AND_REAL_YIELD_2026_12_26.md) · [독립 근거·한도 검토](research/dot_followup_20261226/h8_independent_tail_rule_audit/REPORT.md)

- [n/p 공동학습과 Compact 물리 손실 비교](research/dot_followup_20261226/joint_physics/JOINT_COMPACT_RESEARCH_20261226.md)
- [H6 독립 근거·성능 병목 검토](research/dot_followup_20261226/joint_physics/h6_independent_evidence_20261226/REPORT.md)
- [Task3 변동량 우도 추정 검증](research/dot_followup_20261226/joint_physics/h6_variability_likelihood_audit_20261226/REPORT.md) ([독립 검산](research/dot_followup_20261226/joint_physics/h6_variability_likelihood_audit_20261226/INDEPENDENT_AUDIT.md))
