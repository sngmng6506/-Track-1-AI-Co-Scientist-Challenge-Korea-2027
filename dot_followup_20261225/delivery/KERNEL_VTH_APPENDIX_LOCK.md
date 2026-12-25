# Separate Vth edge appendix to fixed direct-curve competitor
Follow-on alignment with the separately frozen Vth-edge protocol and query/top5 held-view experiments. The primary original6 + highW/opposite_joint (1,873 memberships) competitor report remains unchanged. The observed primary kernel result does not alter model/feature/target hyperparameters or metrics.

- Add exactly four previously defined Vth holdout views: lowVth <= q20 and highVth >= q80 independently for each polarity, 960 fit and 240 held rows per view, sorted held IDs, disjoint design/geometry. Same training data only.
- Reuse unmodified kernel_competitor.py model, no change to λ, α, median lengthscale heuristic, transformations, metrics or monotonicity tolerance. Repeat original six strictly for aligned pooled metrics and compare previously saved primary aggregate fingerprints when available.
- Report Vth four (960 memberships) separately and aligned original six + Vth four (2,137 memberships). Do not merge with primary or choose between models. Maintain no test input, no hidden labels, no CP/circuit claim for the direct curve competitor, no candidate changes, no raw outputs.
