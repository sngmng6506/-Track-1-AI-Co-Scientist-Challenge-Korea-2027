# Prospective cumulative MC accounting for Track 1

## Status and evidence

This is an engineering control, **not** a new score, model result, new research theorem, or competition compliance certification. Zero new Monte Carlo samples, device/circuit solver calls, or training labels. Only mock accounting records were evaluated.

At the frozen public main ce3081fbb061456b31805af863eee9eca090ad08, the authorized starter README §1 says at most 2,000 MC evaluations per design, and §5 specifies that the supplied native functions clamp *individual* calls; variation.py implements this using MC_MAX = 2000. Neither code nor README establishes an exemption for cumulative calls, other carriers, or custom verification. The [official data page](https://aifactory.space/ko/competitions/9332/data) says the answer-generator is not released. The [prior independent H8 audit](../../dot_followup_20261226/h8_independent_tail_rule_audit/REPORT.md) records the problem statement, historical over-limit findings and distinction between official and modeled metrics. The Drive-hosted official problem PDF was not retrievable by the web tool in this pass; no new adjudication is claimed.

The frozen public repository contains a staged carrier identity guard, a held-observation query-budget study, local capacitance budget analysis, and a checkpointed SRAM budget racing replay. These are not a persistent cumulative per-canonical-design evaluation ledger. Local public checkout path inspection and full Python-source grep for persistent accounting terms found no existing equivalent. Existing private H6/H8 execution records were not opened or imported.

## Guard design

- Standard-library SQLite ledger on a private local filesystem. One shared authoritative file across this contest scope; create exclusively once and keep it across runs. Reopen does not create a replacement.
- Strict physical keys: the seven common knobs plus width(s) (device n/p, INV, SRAM separately); numeric values canonicalized at fixed 1e-9 resolution in kit units (explicit half-even rounding), and the actual evaluator receives the canonical values. Seed, carrier, variation law, phase and output rank do **not** divide a design's accounting. Do not later round or relabel exports; re-check exported design identities. This canonical convention is not a universal physical equivalence proof.
- Require documented historical count before first reservation; unknown history is blocked. Previously over-limit counts and late recovered **disjoint** historical charges are recorded, not erased. No historical records were fabricated.
- Atomic reserve under BEGIN IMMEDIATE before dispatch; deny operations if prior + already reserved + requested >2,000. Count even failed/crashed/resumed or differently seeded requests; no refund API. Append-only records with duplicate receipt rejection and ordinary SQL replacement/update/delete protection. Count complete circuit perturbation evaluations, not each transistor inside one native helper call. For conservative planning, charge each evaluated variation sample in proposal-fitting, IID, QMC, antithetic pairs (two evaluations), importance, finite-difference and confirmation, regardless of method. Common random numbers across distinct carriers do not make subsequent circuit evaluations free.
- Guarded native wrappers match starter-kit signatures and route only canonical geometry and the authorized requested count; no actual evaluator is imported by the guard. For custom evaluators, the caller must instrument *all* nested evaluations, reserve their full upper bound first and prevent count-underreporting.
- Caller-provided private SHA-256 fields should bind history evidence and the exact code/model/variation/tape/protocol. A digest format check cannot establish authenticity or completeness. A truly verified cached result may be read without executing a solver; re-execution is not a cache lookup.

## Integration example (schematic, not executed)

```python
from src.mc_budget_guard import BudgetLedger, guarded_logic_mc, guarded_sram_mc

# Do this only once for the actual authoritative private path.
# ledger = BudgetLedger.create(private_ledger_path)
ledger = BudgetLedger(private_ledger_path)
# digest/count below must come from the actual, independently audited history.
ledger.register("logic", dict(d, Wn=wn, Wp=wp),
                prior_draws=known_prior_evaluations,
                history_sha256=history_manifest_digest)
# Native helper imported ONLY in the real runner where authorized; it must not
# be called by any alternate unguarded path.
result = guarded_logic_mc(ledger, logic_mc, frozen_devfn, d, wn, wp,
                          requested_evaluations, fixed_rng,
                          receipt=unique_receipt, phase="confirm",
                          call_sha256=call_contract_digest)
# SRAM analog:
# guarded_sram_mc(ledger, sram_mc, frozen_devfn, d, wpu, wpd, wpg, requested,
#                 fixed_rng, receipt=receipt, phase="confirm",
#                 call_sha256=call_contract_digest)
```

All symbols above are placeholders; example does not invent a known history, geometry, model or evaluation. Device/task3 custom callbacks can use guarded_call with kind device_n/device_p. WAC is not a supported MC key in this implementation; add a prelocked depth-aware adapter only if MC evaluation of WAC is authorized and needed.

## Synthetic validation

`python -B -m unittest discover -s tests -p test_mc_budget_guard.py -v`: 21/21 PASS on the POSIX cloud Python runtime, no actual circuit/MC results. Includes prior 500 + proposal 128 + confirmation 1,372 = 2,000, rejection at 2,001, unknown and late/over-limit history, canonical alias normalization (including altered Decimal rounding/traps), no refund after failed/crashed callbacks, duplicate receipts, SQL OR REPLACE attempts, missing triggers and incomplete history, and both native helper signatures via mocked bookkeeping-only callbacks.

Multiprocess fixture: eight parallel 300-draw reservations for the same key with 100 prior; exactly six succeeded (1,900 total), then the remaining 100 succeeded and one additional draw was rejected.

## Limits and next action

The module is opt-in; **no existing candidate runner was changed or run**, no actual history imported, and no readiness or performance improvement established. It is not a security boundary against a user who edits/deletes the database, uses alternate copies or bypasses the adapter. SQLite transactions cover one shared local file, not distributed machines or arbitrary network filesystems. POSIX file privacy checked; Windows ACL behavior not verified. Private ledger contents, candidate keys/coordinates, actual model/tape digests, and history remain outside Git.

Before any more candidate simulations: recover actual historical records, establish the permitted interpretation of the official cap, freeze canonical inputs and comparison plan, select guarded entrypoints for *every* actual evaluation (including custom paths), independently review counts and preserve the authoritative ledger. Missing history means stop, not start a clean ledger. No new score claim.
