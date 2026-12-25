# H4b same-Ioff SS association: limited descriptive cross-bias support, no independent design gain

Use the provided 2,400 TRAIN rows, five original polarity-ID folds, nominal-legal inputs only. This is retrospective label matching, not a predictive validation split, not a fixed-geometry intervention. Match observed standalone Ioff in fixed .1-decade bins with within-pair difference≤.05 decade, observed Ieff proxy and Cgg load term each within .025 decade. Compare lower vs higher SS by gap≥3 mV/dec, deterministic disjoint pairs. Two fixed SS definitions: supplied extracted SS, and separate Vd=.05 V current secant over Vg=.05–.15 V. The second uses a different drain bias from target full-drain low-gate observations (.10/.20), avoiding an exact same-curve slope identity. Neither target column is used for matches, and response rows only read for matched endpoints in folds with ≥10 disjoint pairs. Both definitions may still encode the same synthetic simulator's latent transfer behavior.

## Frozen support
| Polarity / definition | disjoint pairs selected across folds | qualifying folds / 5 | pairs in qualifying folds |
|---|---:|---:|---:|
| n / supplied SS | 53 | 3 | 37 |
| p / supplied SS | 65 | 5 | 65 |
| n / low-drain curve SS | 37 | 1 | 10 |
| p / low-drain curve SS | 49 | 3 | 34 |

The predeclared requirement of at least 3 qualified folds per polarity AND SS definition fails for n low-drain SS. No relaxation or combined/pooled confirmation. Responses of qualified cells only are summarized below; other response columns were not opened.

## Descriptive matched outcomes
Differences are low-SS minus high-SS in log10 current normalized by each device's own observed Ioff. The matching Ioff tolerance is not exact equality. All listed means weight qualified disjoint pairs within the specified polarity/definition only.

| Polarity / definition | Vg=.10 mean difference (decade) | positive pairs | Vg=.20 mean difference (decade) | positive pairs |
|---|---:|---:|---:|---:|
| n / supplied SS | +.07774 | 37/37 | +.10188 | 37/37 |
| p / supplied SS | +.08498 | 65/65 | +.12223 | 65/65 |
| n / low-drain curve SS | +.08854 | 9/10 | +.14751 | 9/10 |
| p / low-drain curve SS | +.08901 | 33/34 | +.14404 | 33/34 |

The low-SS group turns on faster at nearly the same leakage, which is expected from the definition of steeper subthreshold current slope. Using a separate drain bias and gate range supports the descriptive transfer association in qualified cells but does not establish an independent physical intervention, model improvement, or additional design performance. High-gate Ieff and capacitance load were deliberately matched, so this cannot demonstrate lower FO3 delay; extra low-gate current is not automatically desirable in circuit operation. SS computed by supplied FoM may share simulator assumptions with target. All results derive from existing synthetic nominal one-device data, no correlation/MC/SRAM or gate logic ground truth. The overlap between pairs from the two different SS definitions is not independent evidence, and no outcomes were used to form pairs.

**STOP: cross-polarity/cross-definition support gate failed, and the positive association is an expected transfer-curve phenomenon, not an independent same-leak design benefit.** Do not use to retune candidate or replace the old observed compensation insufficiency. No adaptive threshold relaxation, additional fit, actual iso-leak causal slope, physical validation or submission. Reproduction source sameleak_ss.py, LOCK.md, INPUT_LOCK.sha256, compact_summary.py, public_compact.json. Per-fold support and qualified aggregate metrics only, with no output rows, IDs, candidate coordinates, exact small-cell medians or predictions. Independent fresh process rerun and compact regeneration matched byte-for-byte.
