# Frozen Task1–3 evidence handoff, local format validation, and official preliminary template (26 Dec 2026)

Scope: no hidden labels, new model search, official submission, candidate selection or guard change. There is a meaningful pre-final engineering deliverable, not new model performance. Maintain the prior R11/R19/R4 and all strict guards.

## Task2 exact existing fixed replay and independent audit
The supplied Task2 template is 7×7 rank, knob, Ieff, Ioff, Cgg, Rs, tpd_iso_pct. The last five fields are percent changes, with raw n-only electrical metrics (unretuned) and both-polarity shared-Vth0 same-own-reference-leakage FO3 for delay, ranked by ascending unrounded delay. Three fixed full-data deterministic refits B/B_RBF/offset: re-export all seven rows including diagnostic sidecar. Archived aggregate and comparison numeric discrepancies max **0.0** with exact discrete agreement, all finite, exact round-trip serialization. Independent direct compact equations and TOMS748 instead of Brent: max helper-relative difference 4.44e-16; all actual exporter fields match to 4.73e-12 percentage points, roots to 6.995e-15 V. Each numerical 7/7 and existing internal nominal domain 6/7 HOLD solely Tsh. Across full-data arms root is approximately 56.5–103.7 µV beyond upper nominal limit; clipping alters leakage target. General nominal Vth0 range .25–.50 V and baseline solver bracket .2–.7 V coexist, and retuned Vth0 is not a CSV field. Official output infeasibility is not proved; no reason to change internal hold.

Checkpoint lineage independent audit: comparing fresh fitted arrays to pre-existing Task1 checkpoints gave all equal (B36/36, B_RBF42/42, offset52/52); CP maximum absolute discrepancy 9.095e-13 and loaded-checkpoint vs refit seven-row output maximum 9.24e-14 pp, roots/gates/rank unchanged. Task2 **refits** the same fixed construction, not byte-identical checkpoint loader. No extra candidates or fresh test labels.

## Task3 actual frozen exports, quantitative calibration sensitivity
Using frozen B/B_RBF/offset checkpoints, residual variance coefficient is fit polarity-wise to sample variance (80 groups×40, ddof=1), after subtracting geometry term based on four ±.1σ stencils. Fit only specified training groups before reading input-only targets; no MC resampling, tuning or extra nominal fit. Both nominal and MC train-vs-test exact input IDs/geometries duplicates zero. B existing 40×4 CSV byte-identical. New B_RBF and offset 40×4 shared exact template/order, positive finite; independent calculations agree all 160 numeric memberships within max 6.94e−18, 57/80 and 49/80 exactly equal. Scored sigma_Vtsat in volts; auxiliary log10 Ion SD in decades unscored.

|Model|Prior held-group sigma MARE (reused)|Mean predicted sigma (mV)|Mean abs relative prediction delta vs B|
|--|--:|--:|--:|
|B|9.2939%|27.13437|—|
|B_RBF|9.2860%|27.12843|0.1341%|
|offset_RBF|9.2982%|27.12736|0.2217%|

Prediction differences are not actual prediction errors or evidence of a better hidden score. New diagnostic with fixed checkpoints: delete each of 80 training MC groups per polarity, refit only established nonnegative coefficient, predict same 20 target geometries, 1600 memberships per polarity per carrier. All 480 coefficients positive. Max sigma shift .5753% n / .8089% p, median per-target max .505–.515% n/.728–.731% p, descriptive relative jackknife SE of AVT 1.81–1.82% n/1.90–1.91% p. This is not a population CI, hidden-score bound or additional independent sample. Effects of changing carrier are small; no empirical basis to replace existing Task3. Preserve all three alternatives separately.

## Format and custody
[Read-only structural validator](../dot_followup_20261225/final_format_validator/validator.py), [tests](../dot_followup_20261225/final_format_validator/test_validator.py), [partial aggregate](../dot_followup_20261225/final_format_validator/partial_aggregate.json). The six canonical shapes: 600×70 / 7×7 / 40×4 / 5×12 / 5×14 / 15×4. All sixteen regression tests pass, all six empty templates rejected; the three separate family Task1–3 packages pass local structural checks but Tasks4–6 missing, score/adoption/submission all false. All Task2 sidecar checks preserve HOLD. Task1 B/B_RBF each one finite nonpositive auxiliary Vtsat; offset zero; no automatic invalidity or hidden score claim.

Run local tests only with authorized starter kit:
```sh
cd dot_followup_20261225/final_format_validator
ASK_TRACK1_KIT=/path/to/authorized/starterkit python test_validator.py
python validator.py --kit /path/to/authorized/starterkit --directory /path/to/actual/future/csvs
```
Partial --map arguments accepted. Validator does not certify safety, physical accuracy, final adoption or score, and does not reveal actual rows. Separate private research alternative archive created with all three family folders, prior Task1, new Task2 and Task3, diagnostics, exact provenance, hashes and audit code. No missing candidate rows fabricated/padded; no original data or weights in the handoff archive. This archive is not publicly distributed.

## Official form recovered
Official [contest page](https://aifactory.space/ko/competitions/9332) points to [Track1 preliminary HWPX](https://drive.google.com/file/d/1PTVKZq78GWX-npVyP7im0TuKiiexlHL2/view?usp=drive_link). Exact 168883-byte original retrieved via authorized read-only Drive connector; metadata MD5 matches, ZIP CRC valid. Actual form says plan must omit names, institutions, contact and personally identifying information; only team name matches portal team and team roles/competencies anonymously. Body ≤5 pages including tables/figures, excluding references and §6 resource needs. 19 fields: 1.0–1.3 overview, 2.1–2.3 problem/method/prior art, 3.1–3.3 AI tools/roles/log, 4.1–4.2 timeline and team roles, 5.1–5.2 validation/result, 6.1–6.5 actual resources. Remove marked introductory/right-column guide text on submission. Team name, anonymous composition and actual resources not confirmed, no invention. Eligibility proof separate from anonymous plan. Original and private draft remain separate; previous five-page non-official-format review PDF is not evidence of official HWPX native pagination. Independent evaluator still not available, and no final scoring or submission.


### Editable form draft structural validation
Created a separate private editable HWPX draft (original preserved) containing verified research text, exact template 19 fields and 8 tables, existing 10pt/160% style, anonymous roles/resources left blank when unconfirmed. Independent ZIP/XML/spine, table labels/widths/margins/styles and anonymity check passed. 3 answer fields remain intentionally blank; resource amounts/API choice remain unconfirmed. The native renderer in current environment cannot open even the original HWPX. Thus neither actual Hancom rendering nor five-page compliance is verified; open in Hancom, reflow, inspect visible text/5-page body, complete anonymous team roles/resources, check file type and qualification proof separately. Text-field fallback included privately. This is not a submission and no HWPX or raw predictions published.
