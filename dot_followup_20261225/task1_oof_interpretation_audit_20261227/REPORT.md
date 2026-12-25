# Task1 고정 OOF 해석 충실도 독립 감사 (2026-12-26 KST)
폴더 날짜 suffix는 기존 잠금 이름만 유지한다. 주 분석이 고정 5-fold OOF B_RBF/offset_RBF 모델을 정확히 재현한 후 private endpoint handoff를 보존했고, 본 감사는 다시 학습하지 않았다. 제공 명목 1,200×2 행의 정확한 label/ID/fold, 기존 960/240 분할 및 원-source digest, primary archive parity, 원래 fold 순서와 완전 일치 검증. 각 OOF 예측은 해당 held geometry에 대한 고정 모델 예측이다. Scope는 직접 제공 terminal endpoint 자료에 한함(extracted Vtsat 미비교).

실제 관측에 대한 이전 global Spearman(3 terminal endpoint만) 및 adjusted signed-step OLS의 전체 해당 결과, bootstrap, 그룹·삭제·material contrast 기록을 재계산해 n/p 모두 이전 집계와 **최대 차이 0.0**. 새 모델/동일누설 retune/공식 scoring 없이 제공 관측의 descriptive estimand을 예측에서도 같은 방식으로 계산했다. OOF는 reused development data며 독립 TCAD·실측·실제 미래 실험이 아니다. Bootstrap/삭제 검사는 안정성 진단(모델 기반 및 reused sample), 보장된 모집단 추론이 아니다.

## Numerical fidelity (동일 순위 기준)
|지표|B_RBF|offset_RBF|수치오차 감소|
|---|---:|---:|---:|
|전체 global signed Spearman rho 평균 절대차(48 association)|6.3504e−5|3.3748e−5|46.86%|
|contact-legal global rho 평균 절대차(48)|6.4844e−5|3.6010e−5|44.47%|
|adjusted raw signed-step log10 coefficient 평균 절대차(168)|4.1330e−5|9.8900e−6|76.07%|
|adjusted raw signed-step log10 coefficient 최대 절대차|.00052962|.00007852|85.17%|

Global은 off log10 A, full-gate/drain Ion A, endpoint Cgg F, 여덟 입력, ties-aware Spearman/same 1,024 bootstrap. Adjusted는 off log10 A, supplied full Ion log10, exact .325/.65 low-gate Id log10, Cgg log10, 기존 일곱 official Knob signed step과 Vth0 nuisance, full legal/.75/.85 geometry neighborhoods와 기존 다섯 삭제. r=.65 두 극성 자료 부족 abstain 그대로. Global의 archived excluding-W 7-subset은 예전 비교용 subset일 뿐 공식 seven knob 순위가 아니므로 official order라 부르지 않는다.

## Qualitative interpretation fidelity (두 모델 모두 동일)
- Global full 및 legal 각각: top1 6/6, top3 18/18, **완전 절대 rho 순위 6/6**, signs 48/48. Binned adjusted eta² top1 6/6, top3 18/18. Locked material stable sign 25/25 and winner gates 6/6 유지.
- Adjusted 24 polarity/group/outcome cells: top1 24/24, top3 72/72, **완전 절대 효과 순위 24/24**, signs 168/168, stable sign flag 168/168. Original material stable effects 118/118 same sign and predicted stable/material. Actual deletion-stable top3 21/21 preserved; remaining three were not stable in actual or model, not certified.
- Prior material broad/local sign reversal and ≥2× magnitude-change lists empty; both predictions reproduced no discoveries. No new claim of robust rank switch, nonlinear isolated cause, or effect identified by intervention.

**Decision:** offset의 예측 오차 감소가 기존 관측 descriptive association의 연속적 수치에까지 전이된다. 그러나 기존 B_RBF 역시 coarse/marginal/adjusted qualitative 순위/부호를 이미 모두 복원하므로 해석 순위나 설계 의사결정에서 추가 이득은 관측되지 않았다. 이 자료에서 순위 성능이 향상됐다고 주장할 근거 없음. 실제 동일누설·FO3·회로 안전·설계 optimum·공식 채점과 인과 연관성으로 확장할 수 없다. Existing carrier/candidate guard untouched; no prediction output or raw row/CP/geometry in this aggregate.

Primary/private digest and complete association records remain in local authorized evidence; reproduction here uses no new fit. Code/lock/summary only; no raw IDs, row ranks, predictions or data published.

## Per-outcome negative detail
Global full/legal 12 polarity×outcome×scope comparisons: off/Ion 8 improve, Cgg 4 exactly tied. Adjusted 24 polarity×geometry-group×outcome: 19 numerical MAE improvements, 5 worsening. Ion r=.85 n 1.05225e−5→1.11785e−5, p 6.90508e−6→6.96331e−6; Cgg n-r=.75 6.46025e−6→6.46661e−6, p-full 8.03808e−7→8.04288e−7, p-r=.85 3.12237e−6→3.12273e−6 (Cgg effectively unchanged). Across six supported cells per outcome, average adjusted raw coefficient MAE: Ioff 9.4900e−5→1.7974e−5; lowgate 5.5548e−5→1.0092e−5; Ion 1.1366e−5→7.9884e−6; Cgg 3.50636e−6→3.50607e−6. No qualitative rank or sign change. public_safe.json retains normalised summaries, comparison and negative counts without private file/ID/fold digests or raw predictions.
