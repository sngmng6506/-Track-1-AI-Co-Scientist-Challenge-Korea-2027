# Joint n/p compact modeling — evidence, boundaries, and next decision
The research goal is better competition decisions and reliably predicted device observables, not a new equation merely for novelty.

| Experiment | Result | Decision |
|---|---|---|
| Same-row recovered nominal compact capacity (2400 rows) | mean curve reconstruction errors: 2.95e-6 decade IdVg, 1.88e-6 relative IdVd, 8.15e-7 relative Cgg; no persistent bias gate | no extra free compact-law deformation justified |
| Fixed shared classical rho=.5 (historical paired 5fold; all 2400 held once) | vs reconstructed original separate: -9.64% IdVg, -5.32% IdVd, -15.32% Cgg, -14.93% p95 Ioff; 80/80 gates | strong research candidate, not official result |
| historical boundary/stress 10 views | vs matched separate: -10.02%, -6.12%, -19.18%, -13.41%; 80/80 | corroboration (overlapping historic views) |
| Actual joint direct TabM vs separate TabM | 31.7%,30.1%,23.2%,24.6% improvement but much worse than offset-RBF | retain negative comparator |
| Neural latent residual 2x2 with physics loss | joint+physics composite +1.02% worse than offset baseline | no adoption, does not exclude other NN architectures |
| Torch decoder gradient validation | 25,984 components per FD step pass; structural zeros exact | verified numerical primitive, not predictive evidence |
| Fixed Task4/5 design transfer | worst delay gain 18.3880% ->18.3888%, best area 2% ->2%; no raw pass flips | no material practical design change; no adoption |

The fitted joint classical model uses common train-only geometry features, cubic Ridge and a Gaussian threshold-offset residual, with polarity-specific intercepts and target scaling and fixed task covariance. Current data do not justify PDE residual training without spatial fields. Physics-informed compact modeling and joint/multitask learning are known; this is an application-specific controlled observation. For related prior examples see [Li et al.](https://ieeexplore.ieee.org/ielaam/6570653/7747664/7778193-aam.pdf), [Kao et al.](https://doi.org/10.1109/LED.2022.3168243), [AutoPINN](https://www.mdpi.com/2072-666X/14/6/1150), [Kim et al., SISPAD 2020](https://in4.iue.tuwien.ac.at/pdfs/sispad2020/SISPAD2020_12-2.pdf). No first-ever or official score claim.
Next: distinguish predictive uplift from decision uplift by paired equal-budget local design search with held common tapes and preserving old stress diagnostics. Separately test an input-only optional Task1 export, same-leakage Task2 transfer, and fixed Cint no-sharing ablation justified by weak area-residual alignment. No hidden labels, no actual circuit certification, no public raw/candidate files or checkpoints.

Later separate H6 work appeared on main 80b6b989 with much stronger reported modeled circuit results for a different structure and new candidates. The earlier joint results remain controlled evidence and do not establish superiority over H6. See independent H6 evidence audit, especially held-structure reuse, SRAM variance and conditional reference-like INV seeds.
