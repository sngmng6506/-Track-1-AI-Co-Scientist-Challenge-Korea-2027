# WAC: aggregate-only TabM, robust loss and regularization, held 8

**Research decision: HOLD.** Strong empirical improvement over the physical restricted baseline and the separate seven-target TabM experiment, but the prelocked gate against both strong comparators fails. No deployment or candidate replacement. Only public-safe aggregate results; actual supplied WAC observations, no independent circuit or official score.

## Distinct hypothesis and setup
The prior aggregate projection study was WAC-only direct cubic/RBF totals (4 depth panels) with subsequent Vt0/K inversion and mean train shares, and prior geometry-informed composition transfer still used 7 residual component targets. Neither was this frozen nominal three-total residual head. Restrict outputs to log total Rs, Cint, Cside (actual WAC labels minus frozen nominal prediction), depth-anchor the TabM head, and restore nominal triplet shares using an equal log correction per component. Aggregate closure, share closure (log tolerance 1e-14), zero-depth closure, bitwise frozen core and finite positive modeled currents passed every panel. This guarantees terminal total/share reconstruction algebra only; does not identify physical parasitics nor imply actual post-depth component multipliers are equal.

Official TabM 0.0.3 + torch 2.10 CPU; one CPU thread; same 8 reused WAC development panels as nested seven-target audit (640 outer fit, 160 outer held); 3 prelocked configs (MSE, Huber beta=.5, wider/stronger weight-decay/dropout Huber) x epochs {16,32,64}, same training-only inner hash 512/128 and score as concurrent nested audit. Frozen source seeds 2026122610250 + 1000*pi+100*vi+ci, final fresh fit offset +2000. All eight cells received independent fresh outer re-fit, no post-output modification of config or epochs. Inputs and source bindings verified unchanged, exact comparator parity 0 in all8. Distinct reused panels are not new independent evidence. No monotone penalty was included because sparse/confounded observed WAC depth pairs do not establish universal monotonic component response.

## Held equal-panel means
| method | Ion MARE (%) | Ioff abs-log MAE (decade) |
|---|---:|---:|
| restricted frozen-offset componentwise model | .2157078851 | .0002619796243 |
| direct RBF endpoints | .0611623304 | .0037540519295 |
| aggregate TabM | .0915438800 | .0002621845582 |

Versus restricted: Io​n −57.56%, Ioff +0.0782%; Rs MARE −25.28%, Cside −36.71%, Cint −2.91%, Ieff CP proxy −2.35%, self-polarity delay CP proxy −11.42%. All seven restricted metrics across all eight cells satisfy <=5% no-harm (56/56), but pooled Ioff does not satisfy >=5% improvement. Versus direct RBF: Ion +49.67%, Ioff −93.02%; direct per-cell noharm 10/16, six failures all Ion (both low-depth cells pass). Pooled gains 2/4 and overall cell gates 66/72: FAIL. Improvement versus restricted Ion is meaningful but not dominance. All CP proxy outcomes rely on noisy extracted CP labels; no actual paired circuit test.

| Inner config | mean inner selection score | selected panels | mean best epoch |
|---|---:|---:|---:|
| MSE | .918362 | 0 | 64 |
| Huber same architecture | .732769 | 6 | 64 |
| Huber wider/stronger wd+dropout | .756738 | 2 | 64 |

Huber wins all selected settings under this prelock; fixed cap reached for all configs/panels so no claim of exhausted neural optimization. The aggregate package's outer Ion MARE is 59.08% lower than the separately tested nested seven-component package; Ioff -0.73%, Rs -24.63%, Cside -28.19%. Since architectures, targets, losses allowed, epochs and seed schedules differ, this comparison does not causally isolate target dimension or a loss effect. Neither package is a proof of general superiority/inferiority. Additional training-only experiments with wider budgets would require a new prelock and should be justified by a decision-relevant question; reused outer panels remain developmental. No hidden/test/evaluator access or private per-design predictions, raw data or weights published.
