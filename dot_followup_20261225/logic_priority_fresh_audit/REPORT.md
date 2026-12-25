# Fresh eight-seed fixed-one audit — raw stability under model only, stress failure

Independently reconciled 79 numeric fields of root's public summary to private stored per-call metrics with exact zero discrepancy. Input-lock and root source/lock SHA valid. Original class speed cap inferred from ordered old archive and the same unique old raw+speed all-four/model eligibility mask, without reading coordinates, repeating candidate reconstruction or selecting from the fresh bank. Fresh eight perturbation hashes distinct and none equal the four old selection bank hashes. Same hash for candidate and reference and both carriers within each fresh seed. All 16 candidate and 16 reference helper calls have valid CP counts, finite recorded p99 outputs and correctly nested threshold counts. Stored metrics only; empirical quantiles not independently reconstructed from raw vectors. No model or circuit rerun.

## Independent bank stability (conditional on existing models)

Both models pass all eight new empirical raw p99 + fixed class speed checks, and 2.645 nA scenario p99 + speed. Zero stressed-count + speed passes. Worst paired reference-relative reduction changes only slightly: old same-cell 16.26615% to fresh 16.29931%. Fresh modeled p99 delay max B_RBF/offset_RBF 6.557657/6.563976 ps (old 6.569299/6.578978), p99 leakage max fresh 2.175493/2.179257 nA (old 2.315996/2.319909). With exact shared tape, the offset carrier is marginally slower on every tape (mean +.006947 ps) and has larger leak p99 (+.003358 nA). Fresh relative reductions span 16.2993–17.2837%. The fixed one candidate was selected on the old bank only; these are independent new modeled-tape outcomes, not independent physical observations or proof of a better physical design.

## Exact conditional binomial count bounds — no speed population bound

Fresh 16000 draws **per** carrier: raw 38 exceedances each (.2375%; old .3625%), stress 121 or 122 (.75625/.7625%; old .8875/.9000%), scenario 64 each (.4%; old .55%). Under fixed learned model + supplied iid variation only, marginal one-sided 95% Clopper–Pearson upper raw =.311188% each and stress =.878948/.885657%. These are exactly the previously stated marginal values.

Supplemental Bonferroni family of four raw/stress proportion endpoints (two per carrier) gives simultaneous 95% one-sided upper raw .339304% each, stress .924755/.931630%. Two-sided simultaneous 95% intervals (alpha .05/8 per tail) are:

| Mode | Raw proportion interval (%) | Stress proportion interval (%) |
|---|---:|---:|
| B_RBF | [.152265, .351871] | [.595928, .944903] |
| offset_RBF | [.152265, .351871] | [.601476, .951848] |

These model-conditional intervals support raw exceedance rate below 1%; even lower stress bounds greatly exceed the original .1090908% target. Bonferroni does not assume independence between carriers sharing RNG. Individual-model draws are assumed iid from the fixed helper law, not all 32000 independent physical samples. Fresh sample selection was fixed in advance; confidence does not address model misspecification or candidate geometry extrapolation. **No speed exceedance count is stored**, so no population q99 speed confidence bound or joint leakage+speed safety certificate follows from empirical eight-tape passes. The supplemental four-proportion family is descriptive; it is not the earlier proposed six-endpoint raw/stress/speed family, and cannot replace strict eligibility. Prior conditional stress guard remains failed.

Retain only a non-adopted private priority validation option; no official score, measured silicon, actual safe p99 or submission. Export only aggregate, documentation and source, no private per-tape outputs, identities, geometries, or weights. No push.
