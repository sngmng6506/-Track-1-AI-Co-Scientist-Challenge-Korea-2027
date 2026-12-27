# Fixed-candidate nominal comparator

Use `compare(first_carrier, second_carrier, fixed_candidates, kit)` only after the two deterministic CP carriers have been fitted and frozen by a separate user-authorized process. Their interface is `carrier(dict_of_DEV_KEYS_and_W, polarity, var=None) -> dict_of_CP_KEYS` with scalar or size-one outputs. Each carrier must be deterministic and must not generate any random samples or labels. The comparator does not load, fit, tune or generate data.

`load_candidates(owner_directory, kit)` verifies the SHA256 manifest of the two fixed private candidate files (Task4 and Task5), checks five unique rank slots, reads structure and width fields only, and ignores old prediction columns. It does not export data.

The Task2 knob table uses the same n/p width, each model's own reference leakage, deterministic provided compact/FO3 helpers and closed nominal Vth0 bracket. A root outside that bracket is HOLD, not official disqualification. `allow_outside_nominal=True` explicitly uses the historical starter baseline search [0.2, 0.7] and reports whether every resulting root is inside the nominal domain. A 9-point monotonicity check is diagnostic, not proof on a continuum. The full ranking is held if any of the seven roots is unavailable; comparisons over common roots are clearly counted.

Task4 reports single nominal delay and leakage, and delay change against its model's nominal reference. Task5 reports deterministic nominal RM, WM, Iread and area. The nominal opposite inverter uses the same appropriate type/width CPs as its corresponding devices rather than fake independent perturbations. Candidate geometry legality and exact duplicate input counts are separate from circuit metrics.

The carrier CP outputs (positivity, scalar shape, ideality, derived totals) and optional I-V/C-V curve shapes are checked with the supplied deterministic compact helpers. The comparator never invokes `logic_mc`, `sram_mc`, or perturbation generation, but the caller must independently verify that the carrier implementations themselves have no hidden random/evaluation side effects. Deterministic solver calls are not p99 or 6σ evaluations, and no claim about cumulative MC budget compliance is made.

**All output is owner-private and model-conditioned.** Nominal values and rank agreement cannot establish official pass, official score, physical tails, actual yield, or model superiority in hidden validation. The fixed design panel is selected development data, not independent circuit truth. Do not publish derived outputs without separate authorization.

Synthetic test command (fake kit and fake carriers, no competition datasets or actual simulation):

```
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_nominal_compare
```

Actual model comparison is performed separately using a private runner, only after exact checkpoints and complete full-fit receipt are available.

