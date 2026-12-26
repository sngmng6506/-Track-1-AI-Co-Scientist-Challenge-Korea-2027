# Task5 nonlinear fixed-tape rejection screen — computational PASS (2026-12-26)
이전 fixed-five의 **동일 3개 AVT 조건×4개 기존 seed×2,000회**(120,000 modeled memberships)를 기존 Task1 offset 체크포인트로 직접 불러와 재현했다. 새 설계, 통계적 모델 학습, 난수 seed, 후보 또는 공식 scorer 사용 없음. 원래 unchanged sram_mc 전체 metric/mean/SD/지원도 및 raw/strict 기록의 최대 차이 **0.0**, screen의 네 role CP bitwise 일치, 전체 5 role RNG/tape/지원도 동일.
 
## 동일 helper의 finite-tape enclosure
원래 vm/vw bisection을 k=8/10/12에서 정확히 중단한 interval을 통해 full 22-step sample margin을 감싼다. paired sample의 각 margin interval 중앙 c와 radius r에 대해 μ는 μ(c)±mean(r), sd(ddof=0)는 [max(0,sd(c)−rms(r)), sd(c)+rms(r)]이므로 sample μ−6sd lower/upper를 계산할 수 있다. VM/VW 재조합·population covariance 제거 없이 원래 tape 그대로. Subtraction/radius/functional bounds outward nextafter 및 1e−12 V 수치 cushion; 720,000 full-root point checks, 480,000 interval nesting checks, 360,000 margin membership checks 모두 성공. 형식상 부동소수 전체 인증이나 actual hardware model uncertainty의 수학적 보증은 아니다.
 
|Outer bisection depth k|Strict (<8mV) reject of 60|Raw (<0mV) reject of 60|Full fallback raw|Max upper-lower width (mV)|Logical ids calls incl endpoint checks|
|---:|---:|---:|---:|---:|---:|
|8|29|19|41|35.54688|40|
|10|59|42|18|8.88672|48|
|12|60|51|9|2.22168|56|
 
False strict/raw rejection **0**. k12에서 미해결된 raw 9개 중 실제 원래 WM6 raw pass 6개(반드시 rejection 아님), fail 3개(미해결이므로 원래 full helper로 계속). Strict 모두 60/60 reject, 실제 최초 발견 k8/10/12 = 29/30/1. k12 최대 upper−exact margin 차이 1.13020mV. 근본적으로 실패를 정확히 일찍 확인하는 도구이지 raw/strict 통과 인증은 아니다. Upper가 기준 미만임을 판정하지 못하면 기존 22-step 전체 RM6/WM6와 median Iread, 면적 및 기타 guard를 그대로 확인해야 한다. 새 불확실성 검증/후보 채택 없음.
 
## Measured engineering cost (whole-pipeline)
Unchanged sram_mc + 동일 역할·난수 지원도 capture 대비, 화면의 k12까지 3단계 **모두** 계산(초기 bracket 검사, snapshot/enclosure 포함). 같은 각 tape의 출력을 교호 순서로 timing.
 
|지표|Full unchanged|k12 screen|
|---|---:|---:|
|Median wall seconds per tape|.645214|.320453|
|Sum wall seconds across 60|38.5540|19.4413|
|Logical ids call count|133|56|
 
Median paired wall reduction **49.67%**, min 33.29%, max 54.23%; CPU median paired reduction 49.71%. Logical ids calls −57.89%. 사전 practical gate(60/60 strict rejection, zero false rejection, 모든 parity/enclosure, ≥25% median wall reduction) **PASS**. 29/30/1 early stopping 분포는 이 검증 중 모두 k12를 계산했으므로 실제 early-stop timing이 아니다. 회로·CP 학습모델 또는 하드웨어에 대한 일반 wall-time 보장 없음.
 
## Decision
이 계산 효율은 실제로 기존 모델의 nonlinear rejection을 보존한 실용적 도구다. 다만 실패가 이미 알려진 sample tapes 검증이며, 새 설계 이득·FD false-negative 제거율·공식 p99/수율 보증은 입증하지 않았다. 이전 5 후보와 strict guard 그대로, finite population metric을 실제 six-sigma failure probability로 부르지 않는다. 이후 의미 있는 허용 입력이 확보된다면 같은 screen으로 실패 명확한 candidate를 일찍 제외 가능하지만, 모든 애매하거나 통과할 수 있는 candidate는 기존 exact helper 검증 필요. 반복 후보 proxy sweep의 재개나 physical improvement claim은 하지 않는다. Source/lock/local aggregate만 보존; raw tapes, coordinates, weights, predicted point currents/margins 비공개.
