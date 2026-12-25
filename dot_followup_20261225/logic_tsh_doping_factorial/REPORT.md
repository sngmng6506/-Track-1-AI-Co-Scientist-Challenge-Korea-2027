# Controlled Tsh thinning × doping increment at nominal iso-leak — small compensation, STOP

Four locked arms: frozen 16 originals; Tsh−0.5 nm (replayed prior exact result); logN+0.2 (official increment); those two changes together. No extra doses, width change or optimizer. Both unchanged device carriers; on each legal arm solve a common n/p threshold input to that model's own earlier nominal aggregate leakage (17-grid legal monotonicity/unique bracket, 28 bisections). Existing H4b Tsh-only aggregate and earlier class speed fingerprints reproduce exactly (0 difference on Tsh-only checked aggregate). Original candidates, safety/risk criteria and previous outcomes unchanged.

| Arm | both-model valid roots /16 | reason for remaining invalid | valid class A support | valid class B support |
|---|---:|---|---:|---:|
| Tsh−0.5 | 12 | 4 illegal geometry | 11 | 6 |
| logN+0.2 | 10 | 3 illegal geometry, 3 no legal leak bracket | 10 | 8 |
| combination | 11 | 5 illegal geometry | 10 | 6 |

All four arms jointly valid on 8 originals. All four jointly within original support class A on 7, B on 3. No invalid bracket midpoints or root/delay output failures on any bracketed arm. On those intersections, maximum cross-model Vth0 root disagreement .1174mV; these are model-specific roots, not a guaranteed joint physical input.

## Matched four-arm support comparison (A intersection 7, offset model)

Relative changes from unchanged own-model original at nominal constant aggregate leak.

| Quantity | Tsh−.5 | logN+.2 | combined |
|---|---:|---:|---:|
| Vth0 input shift (mV) | −22.448 | +5.115 | −17.642 |
| harmonic low-gate current | +9.033% | −2.624% | +6.493% |
| harmonic high-gate current | −1.654% | +.932% | −.609% |
| harmonic effective Ieff | −1.022% | +.722% | −.189% |
| load CL | −.808% | +.0003% | −.807% |
| nominal delay | +.221% | −.715% | −.618% |
| 13-node FD log-p99 proxy delay | +1.239% | −.312% | +.790% |
| SS n/p | −1.235/−1.239% | +.403/+.403% | −.856/−.859% |
| DIBL n/p | −10.179/−10.156% | +3.309/+3.297% | −7.068/−7.056% |
| K n/p | −4.806/−4.745% | +.206/+.206% | −4.610/−4.547% |
| Rs n/p | +.898/+1.055% | −3.873/−4.493% | −3.334/−3.842% |

Increasing doping partially compensates the thinning drive penalty through predicted series resistance and current changes, while losing some low-gate benefit. This is descriptive modeled association, not isolated physical causality. The matched log interaction, defined per paired cell as 100*[log(combined/base)−log(Tsh/base)−log(logN/base)], is small: harmonic Ieff +.1210 and CL +.0003, nominal delay −.1207, FD log-p99 proxy −.1301 log units (100-scaled natural log, not literal percentage). B_RBF corresponding interaction Ieff +.1204 and proxy −.1180, combined effective −.189%, proxy delay +.784%. In class B common intersection 3, combined Ieff is about +.191% in both models and the proxy delay about zero shift. Neither the single-arm main effects nor their interaction is enough to bridge the old performance gap.

## Gate on all combined eligible shapes (not just intersection)

Class A 10, B 6 combined shapes retain respective support and both model root/delay validity. Strongest joint effective-drive gain +.799%, A mean −.170%, B mean +.033%; best combined worst-model delay proxy 7.593310 ps versus guards 6.60/6.85 ps. Zero cases meet >=10% joint Ieff gain with CL nonincrease; zero meet unchanged original speed caps. The four-arm paired intersection also yields zero in both gates. Thus no hidden risk evaluation requested, and no new risk calculation, candidate adoption or further geometry/dose/combination. Keep original guards. Equal nominal leakage does not imply equal distribution tail risk, these are learned-model nominal and FD proxy outputs only; no real device, actual p99, official score or physical safety claim.
