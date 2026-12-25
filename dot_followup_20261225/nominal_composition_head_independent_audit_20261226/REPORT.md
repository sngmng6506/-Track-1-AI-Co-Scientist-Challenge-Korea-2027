# 관측 noisy CP 조성 설명 헤드의 독립 수치 감사
기존 fixed mean train component shares 대비 기하별 positive normalized fraction을 예측하는 독립 5-fold 평가. n/p 각 1,200건 제공 명목 CP training 관측만 사용했고, 주 분석의 hash fold, 입력, 알파, ALR, degree 및 사전 gates를 그대로 적용했다. sklearn Ridge 호출 대신 독립적인 train population standardization, 직접 degree1/degree2 monomial expansion 및 중심화 SPD normal-equation solve로 검산했다. 테스트 입력/숨은 정답·명목 carrier·회로 함수를 호출하지 않았다.

|극성/예산|Fixed MAF pp|Linear ALR MAF pp|Quadratic ALR MAF pp|Quad 감소|
|---|---:|---:|---:|---:|
|n Rs|3.11977|.36344|.27557|91.17%|
|n Cside|4.22208|.37467|.37762|91.06%|
|p Rs|3.47458|.38257|.28627|91.76%|
|p Cside|4.09525|.38501|.39207|90.43%|

**4/4 pooled, 20/20 fold gates 통과.** 두 Cside 셀에서 linear가 quadratic보다 아주 약간 낮은 MAF를 보였으며, 사전 지정 quadratic으로 평가했으므로 사후 모델 선택을 하지 않는다. 모든 held fractions finite positive. Max row sum floating residual 1.221e−15 (arithmetic training mean baseline); 원래 학습값 보존, rounding/clipping 없음. 첫 독립 진단의 과도한 1e−15 arithmetic-only 검사가 중단된 사유와 1e−12 수치 허용을 lock amendment에 기록했다. 실질 gate/추정량 변경 없음.

주 분석과 각 4개 polarity-budget×6개 pooled/fold×3개 arm의 MAF·component MAE·p95 row MAF·Aitchison·invalid 및 8개 pooled reduction 검산, 총 **512개 수치 최대 절대차 6.439e−15, 24개 gate 모두 정확 일치**. 두 독립 결과를 각각 기록한 후 비교한 것이다.

## 별도 사전잠금 순위 진단
평가 행에서 **reported extracted component fraction의 순위**만 검증했다. 이는 입력 요인의 중요도 순위가 아니다. 동률은 abstain하는 계약이었으나 실제 모든 해당 가입 항목에 동률 없음. 아래는 fixed → quadratic.

|극성/예산|held unique dominant component|full strict ordering|all pairwise strict ordering|
|---|---:|---:|---:|
|n Rs|100.00→100.00%|80.58→98.92%|93.53→99.64%|
|n Cside|89.92→98.83%|89.92→98.83%|96.64→99.61%|
|p Rs|100.00→100.00%|71.25→98.75%|90.42→99.58%|
|p Cside|92.83→99.08%|92.83→99.08%|97.61→99.69%|

Rs의 dominant component는 기존 fixed share만으로도 완벽히 일치하므로 dominant ranking 개선은 없다. 개선은 reported noisy labels의 **하위 조성 순위나 fraction 정확도**에 국한된다. Cside는 dominant component 일치 개선도 관측했다. 이 조성 예측은 full-data nominal CP 총합과 그 물리적 알짜를 바꾸지 않는다. 개별 보고 CP component에서 R/C 실제 계측값이나 기준 회로 delay를 새로 얻은 것이 아니며, split identification의 물리적 해법이나 official score의 개선으로 표현해서는 안 된다. 기존 명목 curve/회로 모델, safety guard, 후보 선택은 모두 그대로 유지한다. 주 분석의 보조 평가(amended true-held-total oracle)는 주 분석 범위로만 해석하며 이 독립 감사는 그 보조 평가나 curve 계산을 수행하지 않았다.

자료 및 소스는 private aggregate only. Individual rows, CP labels, predicted fractions, weights, test coordinates는 보존/공개하지 않음.
