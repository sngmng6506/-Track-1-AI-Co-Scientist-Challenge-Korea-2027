# Task2 observed work-function compensation: inadequate support — STOP

Task2 determines a retuned work function to match leakage under a nominal knob change. Existing observed directional secants cover the seven official knob steps (plus high-Vth Tsh diagnostic), not Vth0 compensation itself. We therefore tested only input support for predeclared finite +20–60 mV Vth0 shifts. Endpoints must each satisfy every nominal bound and process rule. Seven nuisance-knob displacements use fixed kit-range normalization: each absolute displacement≤.15, L2≤.25, and L2 no greater than normalized target separation, as in the previous knob matching study. Pair ordering and greedy disjoint assignment are fixed before access to observations. Minimum 10 disjoint pairs per polarity; no threshold or dose tuning.

| Polarity | legal inputs | all legal pairs in target band | nuisance-rule qualified disjoint pairs | status |
|---|---:|---:|---:|---|
| n | 1184 | 185190 | 2 | below 10 |
| p | 1179 | 185792 | 3 | below 10 |

Even among these sparse pairs, median normalized nuisance displacement is about 85%/77% of target shift. We did not open any held response columns (the predetermined support condition failed in both polarities). No logIoff/low-gate current, Ieff, capacitance or compensation slope estimate was produced. These are support counts under a particular matching contract, not an impossibility theorem for any structural estimator. The finite geometry data cannot be used as sufficiently matched observed compensation evidence under this prelocked rule. Do not expand matching tolerances after seeing counts or treat the existing fitted-model iso-leakage calculation as observed confirmation. Required new evidence is truly matched work-function changes at fixed nuisance geometry, or independent circuit-compatible evaluations. No changed design, MC, true causal claim or actual score.

Input-only rerun reproduced the complete aggregate byte-for-byte. Reproduction source vth_observed.py and prelocked LOCK.md/INPUT_LOCK.sha256; compact_summary.py generates public_compact.json (counts, hashes and rounded aggregate medians; no exact small-cell step quantiles, row IDs, geometries, pair indices or outputs). Keep exact private pair-lock aggregates separate.
