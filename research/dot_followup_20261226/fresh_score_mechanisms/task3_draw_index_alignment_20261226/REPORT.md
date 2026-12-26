# Task3 observed draw-index dependence audit (2026-12-26)

New practical question, not another SD-model fit: if provided sample indices 0–39 correspond to common aligned process draws across the nominal TRAIN groups, one could exploit cross-group averaging or a stable aligned pattern. The kit does not disclose latent random tapes. We locked a diagnostic before viewing its output, separately for both polarities and two observable outputs Vtsat and log10 Ion. 80 groups per polarity and 40 rows per group; 6,400 observations total. No nominal carrier change, hidden data, new MC or simulated training labels.

Within each group, standardize each output using its own observed mean and population SD. This is an oracle diagnostic, not a deployable normalization. Compare the mean sample-index-aligned pairwise correlation and largest index-space eigenvalue (energy fraction). 1,999 paired-column within-row index permutations, RNG fixed seed 202612261353, preserve within-row V/I coupling. One-sided permutation p=(1+#null>=observed)/2000. The original four hash folds per polarity split 60/20 groups: held mean-profile R² tests repeatability; held top-five train singular directions measure shared structure. Predeclared signed gate correlation>=.10, p<=.0125, held mean R²>=.05 and >=3/4 positive; separate conservative spectral gate energy>=.20,p<=.00625 and top-five held energy>5/39+.10.

| output | nVtsat | n logIon | pVtsat | p logIon |
|---|---:|---:|---:|---:|
| Mean aligned correlation | -.000575 | .001481 | .000752 | .002289 |
| Signed permutation p | .5615 | .2855 | .3745 | .2090 |
| Spectral energy | .065315 | .067396 | .066873 | .065368 |
| Spectral p | .7510 | .5005 | .5670 | .7445 |
| Mean held R² | -.02310 | -.02136 | -.01595 | -.01342 |
| Held top-five energy | .11736 | .13496 | .11394 | .11351 |

All signed/spectral gates fail, all 16 held fold/output/polarity R² negative. The observed shared-index structure is not strong enough to justify a new finite-bank averaging/variance correction. This result does not prove independent latent random sources: labels could be independently permuted or dependencies could be unobserved. Existing geometry-residual AVT remains unchanged; do not repeat alignment/tail/variance search. Replay: python audit.py /path/to/authorized/data; parent reconstructed agent's exact formula and recovered its reported arithmetic. Source and aggregate only, no group IDs, outcomes or profiles.
