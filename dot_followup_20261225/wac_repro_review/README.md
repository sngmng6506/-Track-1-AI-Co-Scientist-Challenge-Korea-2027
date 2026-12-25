# WAC follow-up reproducibility and privacy audit

The seven follow-up scripts (`wac_proxy_rank`, `wac_score_head`, `wac_mechanistic`, `wac_separable`, `wac_component_hold`, `wac_proxy_attribution`, `wac_aggregate_projection`) compiled successfully with Python `py_compile`. JSON outputs parse; recorded source, lock, and dependency hashes matched local files when supplied. Input-only pair reconstruction confirmed 800 distinct geometries per polarity, n=28 and p=25 disjoint primary pairs (held 56 and 50 rows); exact geometry overlap between held and fit rows was zero. Strict matching returned only 4 pairs per polarity and the held comparisons explicitly abstain. No model fitting or repeated expensive evaluations were required for this audit.

## Public source reproduction order

Run from a local copy with the authorized starter kit in the existing expected location and the prior public sources available. The earlier public repository contains `public_summary.json` rather than full local per-cell aggregate files for the depth and endpoint-projection analyses. To obtain their prerequisite aggregate JSONs locally, first run:

1. `python dot_followup_20261225/wac_depth_hold/wac_depth.py`
2. `python dot_followup_20261225/wac_endpoint_physical/wac_endpoint_projection.py`
3. If not already available, run `python dot_followup_20261225/wac_restricted/wac_restricted.py` to obtain its prior aggregate.

Then reproduce the follow-up reports:

- `wac_proxy_rank/wac_proxy_rank.py` before `wac_score_head/wac_score_head.py`.
- `wac_mechanistic/mechanistic.py`, `wac_separable/wac_separable.py`, `wac_proxy_attribution/wac_proxy_attribution.py` use the existing restricted aggregate.
- `wac_component_hold/wac_component.py` uses the depth-hold and restricted full aggregate; run before `wac_aggregate_projection/wac_aggregate_projection.py`. The projection script uses the full prior depth and endpoint projections; its companion component fingerprint is optional in code but needed to reproduce the companion confirmation.

These are local source outputs; do not automatically publish every generated artifact. The mechanistic full aggregate's `cells.*.coef` fields are fitted weights. Omit them from the public aggregate if respecting the no-model-weights boundary; the 16 scalar values are not needed to report failure of the ablation. Other reviewed full JSONs had no row-level raw coordinates, IDs, model weights, or individual prediction arrays; checked aggregate lists had lengths <=20. Source integrity and numerical parity do not imply actual hidden task accuracy.

All reported delay rankings are self-polarity `logic_metrics(CP,CP)` derived from supplied noisy CP, not true complementary inverter delay or actual WAC optimal depth. Endpoint gates are observational predictive comparisons. The 0.3% material-loss threshold is illustrative on the proxy. Attribution substitutes supplied noisy CP components, not clean measured quantities, and natural-log MSE should not be confused with log10 error. The Rs and Ieff one-at-a-time substitutions overlap and should not be summed; group Shapley is a proxy error decomposition.
