# CP-objective ablation and decision-oriented module gate

When comparing kernel-length learning objectives, freeze all data partitions, recovered target coordinates, Ridge trend, kernel support, regularization, initial lengths, optimizer update count and decoder. Predeclare normalized positive weights so a loss magnitude change is not confused with a change in regularization.

- Use squared error versus a robust Huber objective with the same quadratic-region scaling.
- Compute optional coordinate sensitivity weights from fitted-only decoder Jacobians in the raw target coordinates, including the chain rule for any transformed coordinates. Use family-level normalization and mean-one weights. A constant rescaling of a coordinate gradient is largely canceled by Adam; do not assume coordinate weighting improves learning.
- For a hard-sample variant, use a stable fixed subset defined by out-of-fold prediction error within FIT only. Normalize mean weight; never use validation labels to choose the subset.
- Freeze all candidate artifacts and source lineage before a single matched evaluation. Pool row errors to compute prediction-error quantiles, not the mean of fold quantiles. Report both absolute error and optimistic prediction error, physical checks and threshold-side disagreements. Retain null and negative outcomes.
- When a base carrier is selected, evaluate geometry-blocked transfer and decision-relevant circuit roles before adding modules. Deterministic CP-coordinate perturbations can describe local sensitivities, but they cannot identify actual manufacturing tails, six-sigma margins, or p99 delay without independent variation evidence. Respect cumulative simulation budget and maintain distinct nominal, model-conditional and observed quantities.

Generic protocol only. No competition-private data, results, model weights, candidate designs or official-score claims.
