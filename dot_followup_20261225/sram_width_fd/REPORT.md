# Fixed-area PU width increase fails all local FD guards — HOLD

The previous 480-cell width study kept PU width at 15 nm and changed only the smaller PD/PG; this new test instead moves both PUs 1 or 2 nm away from the nominal lower bound at identical footprint, reducing all three n-device widths equally by the same amount. The geometry and the three originally fixed area reductions are preserved. All 282 legal prior support-pool cells (192 original, 63 combined1, 27 combined2) and their 564 fixed legal alternatives were evaluated without outcome-selected point generation. A central 0.1σ FD stencil of 50 perturbed scenarios per cell was used, with the same full work-function offset model and same four AVT modes as the prior study. The prior strict counts, combined raw counts and mean RM6/WM6/current fingerprints reproduced to <1e-8.

| Width increment | FD strict count (kit/residual/adverse/R19) | FD raw count (same modes) | Analytic perturbed box exit |
|---|---:|---:|---:|
| baseline | 0/5/1/5 | 0/13/6/13 | 93.439% |
| +1 nm PU / −1 nm n | 0/0/0/0 | 0/0/0/0 | 79.007% |
| +2 nm PU / −2 nm n | 0/0/0/0 | 0/0/0/0 | 74.082% |

All 282 pairs in both alternative arms lost WM6 and nominal read current in each AVT convention, despite improving RM6 in all pairs. Nominal mean Iread fell by 2.596/5.184 µA. Full geometry-residual scenario mean write-margin reductions are −21.117/−46.896 mV; nominal mean changes are −12.142/−26.076 mV and local SD increases +1.496/+3.470 mV, respectively. Contrary to simply assuming a lowered Pelgrom σ of wider PUs will lower write-margin SD, the FD gradients changed: full-residual mean summed P-device zvt contribution to WM variance increased 26.05/61.54 mV², n-device zvt increased 10.75/31.25 mV², geometry contribution increased 51.55/125.14 mV². A lower input-noise coefficient does not imply lower circuit-output variance. Nominal two-polarity q90 NN support changed from 259/282 to 257/258 respectively, so the reduced Gaussian box exit should not be interpreted as higher neighborhood support.

No newly strict-passing cell, no all-four joint pass or paired improvement, and raw diagnostic passes are lost too. Thus this width redistribution is rejected, not selected for optimization. Improving geometric support alone is not a sufficient surrogate for reducing nonlinear WM variation. The analytic input box-exit probability is not physical failure probability; unchanged independent Gaussian variation, no clipping. This is local model FD only, no actual circuit/TCAD validation, not the separate fixed-five nonlinear test. No new candidate adoption, no changed guard, no official score.

Reproduction: LOCK.md, INPUT_LOCK.sha256, width_fd.py, compact_summary.py, public_summary.json. The source requires prior support-pool reconstruction and authorized private data. Aggregate output contains counts and means only, never row-level geometry or candidate IDs. No push.

Verification: complete independently rerun aggregate is byte-identical (SHA-256 36512612de264cf7f9baf4eb22d03eaad0cf630092783faa39d45e0defa164a8). Compact re-emission is also byte-identical (verified twice); 32 aggregate rows and explicit columns, <16 KB.

With the preceding input pool prepared, run from workspace root:
```sh
python track1_private/sram_width_fd/width_fd.py
cp track1_private/sram_width_fd/aggregate.json track1_private/sram_width_fd/first_aggregate.json
python track1_private/sram_width_fd/width_fd.py > track1_private/sram_width_fd/replay.log
cmp track1_private/sram_width_fd/first_aggregate.json track1_private/sram_width_fd/aggregate.json &&
  echo REPLAY_IDENTICAL >> track1_private/sram_width_fd/replay.log
python track1_private/sram_width_fd/compact_summary.py
```
