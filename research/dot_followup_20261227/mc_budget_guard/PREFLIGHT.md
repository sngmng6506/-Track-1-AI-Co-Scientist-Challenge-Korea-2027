# Private opt-in native replay budget preflight

This standalone, read-only entry point reproduces input mappings and call-count topology of the older fixed-candidate logic/SRAM replay without importing or executing it. No circuit/model/simulator modules are imported. It validates the two owner-only candidate files against the pack and lineage manifest, their official template headers, and the fixed source AST; also includes the source's logic reference. No data beyond the relevant inputs, spec, and manifests are required.

A separately prepared **private** report-bound manifest binds exact original source, pack manifest, spec and evidence-report bytes; its complete-replay count must be independently audited and is a *lower bound*, never a complete lifetime history. Binding hashes do not establish correctness of that assertion. Keep private manifest and resulting summaries separate from reusable code/tests. No candidate values, keys, seeds or digests are emitted in output. No real ledger is created, registered, reserved, or mutated, and no model or MC evaluations occur. Optional existing ledger access is SQLite mode=ro/query_only, in one consistent snapshot; no new ledger when path is missing.

Usage with owner-authorized existing inputs (placeholder paths):

```sh
python -B -m src.mc_budget_preflight \
  --owner-pack /PRIVATE/owner-review-pack \
  --kit /PRIVATE/starter-kit \
  --runner-source /PRIVATE/original/reproduce.py \
  --history-report /PRIVATE/original/REPORT.md \
  --history-bound /PRIVATE/separately-prepared-bound.json \
  --allocation 500 1500
```

Omit allocation for the original static schedule. Supply optional `--ledger /PRIVATE/authoritative.sqlite` **only if the already registered prior counts were independently reconciled**; otherwise history is unknown and no admission. The manifest schema is `ask-track1-report-bound-v1`, scope `reported_lower_bound_exact_lifetime_unknown`, a positive integer `reported_complete_replays`, and SHA-256s `runner_sha256`, `pack_manifest_sha256`, `spec_sha256`, `evidence_report_sha256`. Private manifest files must be mode 0600 (POSIX). Neither manifest nor output authorizes any new draws.

Requested calls are grouped and summed by physical canonical key across aliases. A lower-bound assertion for multiple aliases is conservatively **max**, not sum, absent independently proven disjoint history. Reasons are mutually exclusive, with exact-history/verified prior contradictions and reported lower-bound overruns blocked even if a proposed allocation is small. "SNAPSHOT_ADMISSIBLE_NOT_RESERVED" does not authorize an evaluation; the existing guard's atomically reserved native wrappers would still be required in a separately authorized real runner, with every call path guarded. No actual runner integration/dispatch is claimed by this dry-run.

```sh
python -B -m unittest discover -s tests -p 'test_mc_budget_preflight.py' -v
```

Tests use only synthetic accounting tokens/mock source, not candidate geometry or MC outcomes. This does not establish actual performance, official score, or retrospectively compliant history. Do not publish private bound receipts or historical summaries without the owner's review.
