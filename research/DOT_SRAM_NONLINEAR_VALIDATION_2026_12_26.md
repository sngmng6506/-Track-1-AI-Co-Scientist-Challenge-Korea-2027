# Nonlinear MC gate on all five prior strict FD passes — HOLD

**No strict SRAM pass survived full nonlinear model-based evaluation. No cell passes even the raw numerical thresholds across all four seeds in any scenario.** The nonlinear circuit helper is genuinely evaluated, not approximated by local derivatives; it is still driven by a learned device model, not measured devices, TCAD or hidden organizer truth.

## Locked experiment

The five fixed pre-existing input-supported candidates are exactly all strict full-residual FD passes from the earlier frozen 64-geometry support-pool experiment, not a new optimization (four unshifted, one previously fixed Lg/Tsh/Tsp transformed cell). Two supplied-kit nominal margin thresholds are compared: internal 8 mV / 8 mV / median 31 µA versus raw numerical 0 mV / 0 mV / median 30 µA. Same unchanged full-training OffsetCircuitModel, geometry, width, area and Vth0. No selection, coefficient fit from SRAM outcomes or changes to the kit. Three already locked AVT conventions, four independently seeded tapes 271260–271263 each 2,000 samples, 60 calls to sram_mc, 120,000 total modeled cell draws, all finite/model-valid. The same draw seeds are reset per cell and AVT case for paired comparisons (not mutually independent tapes across cells or coefficient modes). The supplied helper computes sample mean minus six times the standard deviation with ddof=0; current is the sample median. All local geometry and Vt perturbations follow the kit's original independent-transistor Gaussian law.

| Model-conditional AVT mode | n/p (mV·µm) | Strict pass by each seed | Raw pass by each seed | Raw pass across all four seeds |
|---|---|---|---|---:|
| Naive kit_area | 1.217989 / 1.317515 | 0,0,0,0 | 0,0,0,0 | 0/5 |
| Full geometry-residual | 1.016031 / 1.125202 | 0,0,0,0 | 0,2,0,3 | 0/5 |
| Simultaneous marginal nested-BC p95 scenario | 1.059777 / 1.174936 | 0,0,0,0 | 0,0,0,1 | 0/5 |

The geometry-residual point fit has independent held-group support for marginal-device SD and avoids the nominal double counting induced by the total-variance AVT plus explicit geometry. Its 5/20 raw numerical passes occur among just three fixed cells and never in all four seeds. The adverse marginal scenario is **not** a calibrated joint 95% interval. We do not choose a coefficient based on the circuit. Neither strict nor raw threshold passes jointly across all modes and seeds. No promotion, no claimed area improvement at unchanged verified constraints, no external submission.

## Nonlinear vs local first-order behavior

| AVT mode | RM6 range (mV) | WM6 range (mV) | Mean WM6 (mV) | Median Iread range (µA) |
|---|---:|---:|---:|---:|
| Naive kit_area | 28.940–38.194 | −39.112 to −15.935 | −27.168 | 38.725–52.066 |
| Full residual | 47.878–57.342 | −10.316 to +5.523 | −2.508 | 38.779–52.099 |
| Marginal p95 scenario | 43.563–52.984 | −16.966 to +0.477 | −8.257 | 38.784–52.134 |

**Every strict failure is write margin.** Read-margin and median-current components pass the strict thresholds for all 60 model-seed-cell runs. For full residual, nonlinear RM6 is on average 3.372 mV below the earlier FD RM6, nonlinear WM6 13.621 mV below FD (every paired reduction 5.876–23.929 mV), and median current is 0.273 µA below prior nominal current on average. For the marginal-p95 scenario, these respective mean differences are −3.519 mV, −14.605 mV and −0.281 µA. This makes local-FD strict passes inadequate for promotion even under the more defensible AVT fit.

**Support caveat:** 97.9–99.65% of the 2,000 sampled cell draws per tape have at least one of the five local transistor geometries outside the nominal training box (mean across tapes 99.0025%). This is not a measured defect rate or process-failure rate: the kit supplies unbounded Gaussian offsets and the locked PU width is at the nominal lower bound, so two independent PU widths alone imply 75% chance that at least one is below the nominal width bound. No perturbations were clipped or redrawn, and all mathematical model outputs were finite; this is a warning about extrapolation/support, not an invalid-kit flag or a new score. Base nominal NN support does not establish perturbed-circuit support.

With 2,000 draws per seed, this is a check of the specified mean-minus-six-SD metric, **not** a direct empirical verification of rare-event probability at six sigma. The four tapes are an independent-repeat stability diagnostic for the same learned model, not independent physical validation.

## Reproduction / public scope

LOCK.md, INPUT_LOCK.sha256, nonlinear_mc.py, and public_summary.json store the prospective fixed contract, deterministic implementation and aggregate-only outcome. The exact private input and per-seed per-cell output are not for public release. Source requires the authorized kit and preceding private checkpoint/pool generation, plus prior AVT coefficient aggregates. No supplied input rows, geometry IDs/values, weights or sample vectors are in the aggregate. decomposition.py is a separately marked post-gate descriptive arithmetic diagnostic on the same five nominal cells, without new MC or design changes. No push was performed.
