# Paired fixed-five nominal-box escape audit — predetermined diagnostic

Question: Does lifting the two pull-up widths away from their lower nominal bound really reduce the prior ~99% any-transistor box escape, or do unchanged geometry offsets already dominate and/or shifted n widths take over?

Use precisely the five prior fixed nonlinear MC cells, unchanged geometries, nominal area, local independent Gaussian law, role order and four existing 2000-draw seed tapes. No circuit/CP evaluation, new candidate selection, label access, extra seed, or cutoff tuning. No clipping/resampling. Compare baseline (original uniform widths, W_PU=15 nm), W_PU=16, W_PU=17 nm with all three equal n widths reduced by the same delta (area algebra). Any illegal variant is excluded and reported, not replaced. Verify area and geometry constraints from authoritative supplied kit. Reconstruct the same local_var RNG calls as sram_mc, including zvt to preserve tape sequence. Require exact reproduced baseline per-seed/cell box-exit counts from prior PRIVATE_seed_cell_metrics.json across all three AVT scenarios; AVT has no bearing on geometry draws.

Box event = strict < lower or > upper nominal bounds (not measured reliability, train convex hull, or physical out-of-spec). Only varied Lg, Tsh, W, Tis can contribute given the nominal geometry validity; inspect role-by-axis lower/upper and union. Compute observed aggregate rates across five cells × four seeds with same tape reused across cells and alternatives, so no inference as independent pooled sample. Report:
- empirical role × dimension per-transistor events and dimensional any-role, separating width-only, geometry-only, both;
- any-cell union, geometry-only union, PU-width union, n-width union, and given-geometry-inside width escape; paired repaired/new escape rates for width alternatives;
- exact analytic normal marginal/independent-product probabilities for same events, summarized over fixed cells; cross-check empirical baseline from prior gate;
- nominal both-polarity NN diagnostics using fixed prior 90th percentile nearest-training-distance contract, no new perturbed NN or ranking;
- separate minimum contact-process diagnostic (not part of box event), no redefinition of box bounds.

Prior fixed geometry cannot be changed; box support is not safety. Aggregate-only JSON with no cell-level data or coords/samples; no public input NPZ/previous private metrics. Source and lock reproducible with authorized kit and prior fixed-cell files. No push by this worker, no candidate promotion.
