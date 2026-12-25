# Why near-99% SRAM geometry-support escape cannot be repaired by width alone

**Model-input diagnostic, not circuit safety, official score, or a new candidate.** Fixed five earlier full-residual strict-FD cells; their prior nonlinear model evaluation had no four-seed strict/raw pass. The exact existing local Gaussian tapes (five independent role calls, including unused zvt) are regenerated for four seeds × 2,000 draws. All 60 earlier box-exit counts are reproduced exactly across three AVT scenarios. This diagnostic does not evaluate the device surrogate, SRAM circuit or new MC outcomes; box escape is independent of AVT. The only counterfactual is to raise the nominal PU width by fixed 1 or 2 nm and reduce each of the three identical nominal n widths by the same amount. All 15 nominal cells remain legal, the five geometry vectors and each original area unchanged, and all retain both-polarity nominal NN support under the previously locked criterion.

## Results — empirical percent of 40,000 cell-seed-draw memberships per arm

| WPU (nm) | Any width exit | PU-only width (no n-width exit) | Any n-width exit | Geometry-only-union (ignoring W) | Any geometry or width exit | Solely width-caused exit (geometry inside) | Exact analytic any exit averaged over five cells |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 75.200 | 75.175 | 0.025 | 96.018 | 99.003 | 2.985 | 98.999 |
| 16 | 19.638 | 19.638 | 0 | 96.018 | 96.693 | 0.675 | 96.796 |
| 17 | 1.275 | 1.275 | 0 | 96.018 | 96.053 | 0.035 | 96.044 |

Among all cell draws, the dominant *unchanged* dimension is Lg (82.648% any-role exit, all upper-bound), followed by Tis (30.243%), then Tsh (22.228%). These dimension-level events overlap; they must not be summed. The 2nm width change repairs 2.95 percentage points of prior any-box exits and creates none in the observed paired tapes. Analytic independent Gaussian products give baseline geometry-only mean 95.994%, implying no width-only change can remove more than 3.004 percentage points of the baseline mean any-box probability for these fixed geometries. The n-width shift does not transfer the original PU-width problem to n roles for these cells. At the same time, a 98.3% relative decrease in observed width escapes corresponds to only 2.95 percentage points of total escapes. No perturbed minimum-contact-rule failures occur on these tapes; that separate diagnostic is not folded into the box event.

The supplied bounds define the nominal design domain; this is not actual training convex hull membership, measured yield, six-sigma defect rate, or a claim that every input beyond a bound is erroneous. Nominal NN support still does not show perturbed joint support. The four repeated seeds are shared between alternatives and cells, so the pooled percentages are descriptive memberships, not independent Bernoulli confidence samples.

## Engineering implication

Increasing both PU widths can directly reduce width-boundary extrapolation on each PU without losing nominal area, but almost all of the prior box-escape burden comes from geometry offset near other boundaries, predominantly upper Lg. Thus width increase alone is not a meaningful solution to perturbed-domain exposure. This does **not** say the width increase cannot improve transistor mismatch or nonlinear write margin; those are separately checked by the sibling held nonlinear circuit experiment, and increased pull-up drive can also worsen writeability. If actual margin improvements require large Lg/Tsh, moving geometry into the box may trade off effective area and read/write margins. Do not clip the prescribed random law, weaken strict constraints, or treat box exposure as measured failure probability. A future support-aware design screening needs to jointly account for Lg/Tsh/Tis/W boundary probabilities and actual independent circuit validation.

Reproduce using `escape_audit.py` and `LOCK.md` with authorized local kit and fixed private cell/previous gate artifacts. `aggregate.json` contains summaries only; no candidate coordinates, input arrays, or per-cell/tape outputs.
