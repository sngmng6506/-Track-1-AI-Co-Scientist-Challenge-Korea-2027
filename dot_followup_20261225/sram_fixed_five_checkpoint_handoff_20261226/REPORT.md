# Exact fixed-five Task5 nominal checkpoint handoff audit

This is engineering lineage/nominal replay only; not a new research variant or physical validation. Existing five private FD-pass candidates (four original, one combined1), previously all rejected in nonlinear model MC for strict and raw all-seed feasibility, unchanged. Earlier fixed-five nonlinear runner did a deterministic full offset fit; its post-gate decomposition reported five nominal rm/wm stats and exact FD nominal Iread. Previous 480-shape handoff checked a different design set. No prior frozen offset/B_RBF checkpoint-only same-five nominal parity found.

## Reuse contract
- Old sram_nonlinear_mc/INPUT_LOCK.sha256 all four dependencies verified by original locked_inputs routine, including exact geometry and role widths, legal bounds, support, frozen area/FD gate statuses. No input selection.
- Existing immutable offset_RBF and B_RBF Task1 checkpoints loaded with their own strict loader validations (allow_pickle=False, canonical array and source/metadata digests, base-carrier SHA, same training provenance). Preserved existing coefficients, nominal zero-variation call. Explicitly reject any pandas CSV read or adapter refit call. Two deterministic nominal sram_metrics evaluations on the same five rows, 25 role memberships per model, no finite-difference or MC calls.
- All nominal CP positivity/finite/threshold guards pass and all fields other than Vt0 are bitwise identical across the two loaded model carriers. No comparison of stochastic output or model-state array byte parity to the historical re-fit (not archived).
- Loaded offset nominal Iread exactly (bitwise) matches every one of the five archived FD Iread values under both full-residual and adverse p95 scenario. rm/wm nominal min/median/mean/max match the historical post-gate decomposition aggregate exactly (maximum absolute deviation zero for both scenarios). This links the newly packaged nominal checkpoint evaluation to the historical nominal output on the actual same cells, not proof of the complete historical FD/MC tape or real performance.

## Aggregate same-cell nominal differences only
Offset minus B_RBF, unchanged exact fixed-five cell set. No claimed mean−6SD improvement from these nominal values.

|Metric|Mean signed difference|Mean absolute difference|Maximum absolute difference|
|--|--:|--:|--:|
|Vt0 (mV, 25 role memberships)|+.16961|.16961|.56489|
|rm (mV, five nominal cells)|+.14205|.15488|.49002|
|wm (mV)|+.05533|.05533|.10755|
|Iread (μA)|−.03785|.03785|.09716|

These marginal nominal differences are small and do not alter any stochastic conclusion. Nominal margins are not the same as official mean−6SD margins; nominal Iread is not sample median Iread. Existing full nonlinear model rejection and strict guard remain; no reranking, template export, candidate promotion, evaluation count increase, or submission.

Source/lock/aggregate: audit.py, LOCK.md, aggregate.json, run.log. All actual coordinates, per-cell outputs, widths, arrays, weights and checkpoint identities kept private; no raw rows disclosed or written by this audit.
