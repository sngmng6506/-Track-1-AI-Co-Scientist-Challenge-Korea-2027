# Matched downstream transfer audit protocol

A change to a compact-parameter predictor should not be adopted solely on device-curve accuracy.

1. Freeze the common compact decoder, preprocessing, data splits, parameter coordinates, kernel regularization and training update count. Compare the fixed-kernel baseline, CP-objective arm and additional curve-objective arm. Refit each on all permitted training observations only after the held device evaluation. Keep full-fit predictions distinct from held error.
2. For parameter sensitivity, compare the same perturbations, root-bracketing policy, raw signs and ranks. Report unbracketed roots explicitly; do not fill them from another model.
3. For variability, use fixed held-group observations and train-only variance calibration. Distinguish exclusion of target nominal observations from variance-only held splits.
4. For fixed circuit designs, compare identical geometries, width values and deterministic nominal evaluators. Keep nominal margins/delay and Monte Carlo quantiles separate. Never use nominal equality as a certificate of tail feasibility; do not dispatch new variation draws without a cumulative per-design budget check.
5. For depth transfer, separate held terminal-current prediction, capacitance proxy error and nominal modeled grid-minimizer agreement. Zero model-conditional regret does not establish true optimum.
6. Preserve matched results, including null transfers. Compare loss choices (MSE vs Huber) under identical continuous-kernel fitting before attributing a gain to robust loss. Sensitivity weighting or tail-aware losses require prelocked controls and held decision-relevant metrics.

This is a generic research protocol, not a claim of competition scores or device/circuit safety. No training data, model weights, candidate geometry, measurements, private evaluation outputs or hidden evaluator information is included.
