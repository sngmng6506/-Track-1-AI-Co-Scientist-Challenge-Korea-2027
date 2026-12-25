# WAC composition-anchor transfer 강한 직접 비교군 독립 검산
주 분석이 이미 정확한 고정 direct_WAC CP cubic 및 직접 관측 endpoint cubic/cubic_RBF를 모든 8개 fold에서 수행하고, held response를 읽기 전에 예측 NPZ를 동결했다. 이를 다시 학습하지 않고 비교군의 동결 예측만 독립적으로 읽어 동일 제공 held labels에 대해 점수를 재계산했다. 주 분석과 별개로 input-only mask를 먼저 고정했고 n/p 각 4 fold 모두 640/160, 8D 및 ID 교차 없음, low/high는 기존 grouped depth mask와 정확히 일치했다. 실제 saved held 인덱스/깊이 및 주 분석 ID digest와 완전 일치, 원자료/코드 hash 및 예측 NPZ 변경 없음. 이전 데이터와 분할을 재사용한 개발 검증이며 새로운 독립 물리 시험이 아니다.

- Direct CP legacy 7개 점수: 관측 Ion MARE/Ioff log10 MAE와 추출 잡음 포함 Rs/Cside/Cint 및 CP-derived Ieff/self-polarity delay proxy. 후자는 실제 paired FO3가 아니다.
- Endpoint cubic/cubic_RBF: 정확한 기존 관측 Ion/Ioff 학습 타깃 및 양 끝 current score (same A, log10, relative error)만 사용. 4개 depth block은 이전 아카이브와 동일, 4개 hash views의 endpoint 비교는 주 분석의 사전 고정 확장. 직접 endpoint 모델은 full CP, 정전용량, 실제 회로 delay를 출력하지 않으므로 그런 지표는 추가하지 않는다.
- 독립 점수와 primary 388개 수치, 기존 direct_CP/endpoint 아카이브 144개 수치 최대 절대차 **0.0**, legacy vs endpoint 동등한 Ion MARE/Ioff logMAE 공식의 산술 차이 최대 6.939e−18. No fit, no new model, no hidden label or scorer.

## 공통 직접 관측 endpoint 비교
평균은 각 160행 cell의 동일 가중치 평균. Ion MARE는 %로 환산, 누설 오차와 꼬리는 log10 decade. B는 nominal partition composition을 적용한 주 분석 집계로 읽었으며 새 모델 실행 아님.

|그룹/비교군|Ion MARE (%)|Ioff log MAE (dec)|Ion p95 abs log (dec)|Ioff p95 abs log (dec)|
|---|---:|---:|---:|---:|
|depth4 direct CP|1.458419|.04220422|.01632027|.12292145|
|depth4 direct cubic|.082361|.00653824|.00097965|.01779205|
|depth4 direct RBF|.075288|.00478997|.00092875|.01278016|
|depth4 B (main)|.109549|.00026576|—|—|
|hash4 direct CP|.869148|.02714226|.00975639|.06949489|
|hash4 direct cubic|.057082|.00398419|.00063464|.01172087|
|hash4 direct RBF|.047036|.00271813|.00056804|.00802623|
|hash4 B (main)|.051329|.00025843|—|—|

B의 Ion MARE는 depth4의 direct cubic/RBF보다 각각 33.01%/45.51% 큼, hash4의 direct RBF보다 9.13% 큼. Ioff log MAE는 direct RBF 대비 depth4/hash4 각각 94.45%/90.49% 작음. Coherent CP comparator인 direct_CP를 이겼다는 사실만으로 최강의 실제 관측 전류 추정법이라고 결론내릴 수 없다. 반대로 direct endpoint head가 Ion을 더 잘 맞췄다는 것만으로 CP 일관성 또는 실제 회로 최적성이 더 좋다고 주장할 수 없다.

사전 G3를 독립 재검산: per-cell 42/48, depth4/hash4 group 9/12. 미통과 6개 cell 항목 모두 Ion MARE (n_high 두 직접 endpoint, p_high 두 직접 endpoint, n_random/n_random_new 각 direct RBF). 그룹 미통과 depth4 direct cubic/RBF Ion MARE, hash4 direct RBF Ion MARE. G3 불충족 유지. 기존 R4, 실제 다중 깊이 동일 형상 및 n/p paired FO3, source score 미확인. 동일 proxy/가중치 탐색 또는 무조건적인 후보 채택의 근거가 아니다. 개별 예측값, 후보 좌표, 원자료, 가중치 공개 없음.
