# Work-function anchored offset: fixed Task2 iso-leak transfer

**Result: numerical PASS, nominal-range HOLD, no adoption.** The work-function anchored threshold offset model is replayed through the exact same seven reference knob steps, width 20 nm, model-own reference leakage, bracket [0.2,0.7], Brent and original 30-step bisection. Each model still must respect nominal Vth0 input bounds [0.25,0.50] V to pass the separate engineering gate. Nothing is rounded to a bound, clipped, re-targeted, optimized, or submitted.

| Model | Numerical / 7 | Nominal-range / 7 | Tsh root over nominal limit (µV) | Leakage residual at endpoint |
|---|---:|---:|---:|---:|
| B | 7 | 6 | +56.88079 | +0.1830278% |
| B_RBF | 7 | 6 | +103.70630 | +0.3322840% |
| offset_RBF | 7 | 6 | +56.53991 | +0.1821119% |

- Offset numerical maximum own-reference leakage residual 7.994e-13% and baseline bisection discrepancy 1.465e-7 percentage points. All root grids monotonically decreasing and uniquely bracketed. Tsh remains outside the nominal range even when the more accurate nominal device model is used.
- Offset against B: delay discrepancy mean/max .00217158/.00427370 pp, rank and sign agreements 7/7. Against B_RBF: .00140658/.00288514 pp, rank/sign 7/7. Raw n-device Ioff sign 7/7 against B and 6/7 against B_RBF; not the scored Task2 target. Relative shift of Tsh toward B is not proof of hidden accuracy.
- Independent transistor-current precision diagnostic: increasing the prescribed current bisection depth from 24 to 64 changes the positive Tsh root overrun by only 5.14e-11 V, endpoint leakage residual stays +0.1821103%. This is not a numerical-rounding error. Clamping would violate equal-leakage; do not use the endpoint as a replacement root.
- Archived baseline replay fingerprint reproduced to maximum 6.0e-13 in the reported diagnostics; fixed old B/B_RBF comparison also matches within 1e-8.

This is surrogate-only and does not establish true circuit iso-leak performance. No R11 artifact, independent truth, actual score, or new MC is available. The offset remains an experimental alternative, not evidence to change the existing Task2 candidate.

Reproduce (from the private starterkit workspace) using the existing delivery/task2_iso_replay.py, latent_kernel/task2_hybrid_replay.py and task2_tsh_precision.py, and task1_vt_offset/offset_circuit_model.py:
```bash
python task2_vt_offset/task2_offset_replay.py
python task2_vt_offset/tsh_precision_offset.py
```
The baseline_fingerprint.json preserves prior summary metrics only, not candidate rows or raw training data. Both new JSON aggregates also exclude submission rows and model artifacts.
