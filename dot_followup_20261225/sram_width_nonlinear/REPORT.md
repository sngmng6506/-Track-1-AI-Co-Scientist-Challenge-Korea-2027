# Equal-area widening of SRAM pull-ups — STOP

**Widening both pull-ups from 15 to 16 or 17 nm at fixed area worsens every paired nonlinear write-margin metric.** This is a model-based negative result, not an observed yield result. The lower-bound-width support issue alone does not determine the circuit constraint.

Prospective lock: same five frozen input-supported full-residual FD-pass cells that failed the previous nonlinear gate (four original, one transformed). Preserving the kit area exactly, increase each PU by 1 or 2 nm and decrease all equal PG/PD by the same amount. No change in geometry, Vth0, guard, variation law or area. All ten alternatives were nominally legal and satisfied both polarity NN q90 support before evaluation. No selection, clipping or optimization. Prior width-only work fixed PU at 15 nm while varying smaller PD/PG; this is distinct, but inaccessible R19 artifacts preclude claims about every historical trial.

Three prespecified AVT conventions (naive kit area, proper geometry-residual, simultaneous marginal adverse p95 scenario), four independent-seed tapes, 2,000 draws each, same seed reset per design/mode. **120 alternative nonlinear helper calls, 240,000 modeled draws**, all finite and model-valid. In addition, 12 baseline calls (24,000 modeled draws, one pre-existing cell × three modes × four seeds) exactly replay every original recorded metric, validity and support count, with identical RNG-draw fingerprints across comparisons. The previous baseline's 60 results are matched without selection. Independent stdlib reanalysis verified all raw/strict pass counts, all-seed/mode intersections and paired mean/SD changes against private per-cell records.

| PU nominal width | AVT convention | Strict / raw passed (20 tapes) | Mean paired WM6 Δ (mV) | WM mean Δ (mV) | −6 SD penalty Δ (mV) | Mean paired RM6 Δ (mV) | Median Iread Δ (µA) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | naive kit area | 0 / 0 | −40.631 | −14.721 | −25.910 | +1.810 | −1.642 |
| 16 | proper residual | 0 / 0 | −36.847 | −14.423 | −22.424 | +1.921 | −1.646 |
| 16 | adverse marginal p95 | 0 / 0 | −37.665 | −14.485 | −23.180 | +1.910 | −1.647 |
| 17 | naive kit area | 0 / 0 | −94.261 | −32.638 | −61.623 | +3.410 | −3.274 |
| 17 | proper residual | 0 / 0 | −86.210 | −31.972 | −54.238 | +3.665 | −3.284 |
| 17 | adverse marginal p95 | 0 / 0 | −87.979 | −32.113 | −55.866 | +3.635 | −3.284 |

Strict thresholds RM6≥8 mV, WM6≥8 mV, median Iread≥31 µA; raw thresholds RM6≥0, WM6≥0, median Iread≥30 µA; area unchanged. Across all 120 matched seed/cell variants, **zero positive paired WM6 changes**; each arm has zero all-four/all-mode raw or strict passes and zero strict paired gains. Mean any-transistor nominal training-box exit falls by 2.31 percentage points (+1) or 2.95 pp (+2) versus matched baseline, but this modest support improvement coexists with much worse writeability. No inference of physical defect/exit probability from the model. In the proper residual mode, the −22.424 and −54.238 mV added dispersion penalties account for about 61% and 63% of the WM6 losses. Stronger pull-ups and weaker equal n widths can produce worse writeability and greater combined circuit variation even if the enlarged PU area itself reduces its Pelgrom component; this mechanism is consistent with the observed paired changes, not separately identified physical causality.

Stop the fixed-area equal-n widened-PU direction per lock. The previous FD successes are not promoted, and no actual safety, score, or submission result is claimed. The adverse-p95 coefficient scenario is not joint confidence. The conditional model-based mean-minus-six-SD metric is not empirical six-sigma rare-event verification. Preserve private records locally. Source/lock/hash manifests and aggregate summary contain no candidate coordinates, raw Monte Carlo arrays or weights; detailed records stay private. No push by this standalone process.
