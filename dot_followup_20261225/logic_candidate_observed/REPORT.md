# Frozen one-candidate observed nominal residual support: insufficient local data — STOP

Use exactly the root-frozen prior raw+speed candidate (private input hash recorded), no new design or threshold changes. Candidate already selected by full-data model comparison and accordingly NOT an independently chosen holdout. Validate both nominal role geometries within bounds/process. Apply same fixed 8D log-feature per-polarity standardization and TRAIN leave-one-out nearest-distance q90 radius used in previous anchor-local support audit. Neighbor must be nominal-legal, within q90 radius with role-specific width, and within ±.025V of candidate's input Vth0. Criterion locked at minimum ten rows per polarity and three occupied original OOF folds. Count identical eight-coordinate matches separately. No output labels or predictions used for selection.

| polarity | nearest distance / q90 | legal rows within radius | legal plus Vth tolerance | occupied OOF folds | exact same eight inputs |
|---|---:|---:|---:|---:|---:|
| n | 1.025385 | 0 | 0 | 0 | 0 |
| p | .803431 | 4 | 2 | 2 | 0 |

Neither qualifies. The intended local-vs-global held B_RBF / offset_RBF current error comparison could not be executed responsibly: **no local observed residual estimates were made**, and no held labels/models were fitted or read by this experiment. Do not widen radius or select nearest low-error points. Existing global held curve accuracy is not evidence that this particular candidate's high-/low-gate effective current or Ioff is equally accurate. There is no exact same-input single-device observation for either role and no observed common-geometry circuit result. Even adequate near neighbors would not be actual candidate measurements or p99 safety evidence.

This is a meaningful negative data-support result about this specific frozen priority point, not a proof of failure, impossibility across all designs or true physical safety. Retain all original guard statuses, candidate lineage and no adoption. Require independent matched nominal device observations and circuit-compatible stochastic validation to resolve actual accuracy.

Reproducibility: local_observed.py, LOCK.md, INPUT_LOCK.sha256, public_summary.json contain input-only counts, radius ratios and hashes, no candidate coordinates/IDs, rows or model weights. Private NPZ remains private. Second-process aggregate byte-identical; no push from slot.
