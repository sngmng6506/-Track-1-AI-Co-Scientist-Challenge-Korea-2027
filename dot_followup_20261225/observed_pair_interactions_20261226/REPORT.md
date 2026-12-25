# 관측 명목 저게이트 전류 비가산성: 고정 2×2 대조
**새 대리모델 학습·후보 변경 없음.** 기존 Task2 국소 방향쌍/동일누설 근사와 H4c Tsh×logN 모델 factorial은 서로 다른 분석이었다. 이번에는 제공 합성 물리 시뮬레이터 명목 관측 행 n/p 각 1,200개만 사용했으며, 예측값이나 CP 추출값을 사용하지 않았다. 실제 독립 소자 계측·회로 성능·숨은 평가가 아니다.

## 사전 고정 계약 및 결과
사전 잠금한 다섯 쌍 Lg×Vth0, Tsh×Vth0, W×Tsh, ksp×Tsp, Lg×logN의 각 극성 내 입력 중앙값 2×2 분할. 4개 출력은 full-drain log Ioff, 저게이트 (Vg=.325,Vd=.65) log10 current, 고게이트 (Vg=.65,Vd=.65) log10 current, Cgg(Vg=.65,Vd=0) fF. 고게이트는 관측 grid 자체이며 half-drain 보간 또는 Ieff와 다르다. 각 셀에 같은 가중치를 주어 main X/Y와 차분의 차분 D를 계산했다. 표준화 및 가족 120개 대조의 Welch–Satterthwaite Bonferroni 95% 구간을 잠금대로 적용했다. 이는 독립 표본을 전제로 하는 진단용 구간이며 fixed synthetic design 표본의 반복 추출이나 물리적 인과 보장이 아니다. 입력 상관관계·셀 내부 분포와 다른 변수에 따른 교란은 남아 있다.

- 전체 10개 쌍×극성 모두 지원(최소 셀 290, 최대 310), 40개 D의 nominal 95% 구간 6개만 0 제외, 보정 구간 4개만 0 제외. 네 결과는 모두 사전 material 기준(>=.10 SD 및 우세 main 대비 >=25%)까지 충족했다.
- 여섯 나머지 입력의 셀 평균 표준화 범위 최대 .24784 SD. 잠금된 .25 기준은 넘지 않았으나 이 값 자체가 잔여 교란의 부재나 조건 일치를 뜻하지 않는다.
- 교차 극성 동일 부호·material 결과는 아래 **저게이트 current의 두 쌍뿐**이다.

|쌍/극성|main X (dec)|main Vth0 (dec)|D (dec)|Bonf. 95% raw interval (dec)|D/SD|D magnitude / dominant main|10^D|
|---|---:|---:|---:|---|---:|---:|---:|
|Lg×Vth0 n|−.2462|−.5818|−.2115|[−.3161,−.1069]|−.5190|36.36%|.6145|
|Lg×Vth0 p|−.2168|−.5501|−.1463|[−.2527,−.0399]|−.3699|26.60%|.7140|
|Tsh×Vth0 n|+.1986|−.5717|+.1709|[+.0621,+.2797]|+.4194|29.89%|1.4822|
|Tsh×Vth0 p|+.2080|−.5536|+.1519|[+.0444,+.2594]|+.3840|27.44%|1.4187|

D = (high Vth0 − low Vth0) log drive contrast in high geometry group minus the corresponding low geometry group contrast. Therefore these **coarse observed averages** associate larger Lg with stronger negative Vth0 drive relation, while larger Tsh associates with weaker negative Vth0 drive relation. The displayed 10^D is a ratio of geometric-mean current ratios across these groups, not a new design-level change, actual delay, or per-device causal response. At this coarse level the best equal-cell additive approximation misses each cell mean by |D|/4: Lg n/p .05288/.03658 decades; Tsh n/p .04272/.03797 decades.

## Negative results and practical limits
- The other 36 interaction tests do not satisfy the prelocked material criteria. In particular, all off-current, full-gate current, Cgg studies lack a familywise nonzero D. Two nominal-only findings (n Lg×Vth0 high-gate and n ksp×Tsp Cgg) do not pass the family correction and must not be selected.
- Such negative results do not show strict additivity; finite conditional uncertainty and broad bins limit the check. The results do not identify continuous local partial derivatives, actual same-leak FO3 tradeoffs, p99 performance, or a globally causal feature importance ranking. Training data were used in previous research and are not a new independent dataset.
- This observed coarse interaction is actionable as a measurement priority: when an authorized independent paired reference becomes available, predefine Vth0-conditioned Lg/Tsh low-gate (plus high gate, cap and true FO3) observations instead of inferring mechanism solely from global marginal effects. These data alone are no basis for new candidate search, replacing models, or relaxing guards. No practical speed gain or new world-first claim.
- Replay verification: an independent pandas groupby implementation reproduced all 120 contrast estimates/SE and Bonferroni endpoints; maximum absolute discrepancy 3.553e−15. Source/lock/detail aggregates retained, no individual IDs, cutoffs, rows or supplied data exported.
