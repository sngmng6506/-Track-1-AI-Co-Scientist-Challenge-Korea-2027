# Task3: geometry-conditional positive variance residual, QLIKE
The single fixed morphology-conditioned residual multiplier was fitted only to actual supplied MC TRAIN groups, preserving the existing geometry variance and normalized baseline AVT. No clipped positive residual label or generated simulation labels. Eight old grouped folds; 160 held groups of 40 draws, all original baseline metrics exactly replayed. Repeated old partitions are exploratory.

| Held metric | Constant residual + geometry | QLIKE logvariance correction |
|---|---:|---:|
| SD MARE | 9.2981869% | 9.3274422% |
| RMSE | 3.045339 mV | 3.055462 mV |
| Centered variance score (lower better) | -3.111512205 | -3.111440107 |
| 90% nominal coverage | .900469 | .900156 |
| 99% nominal coverage | .9878125 | .9878125 |

70/160 paired wins, only n3 fold MARE improves. Old material gates 4/6 matched and stronger B_RBF, QLIKE proper gates 0/2. Gradient FD max 4.265e-10, KKT 3.20e-13, held positive multiplier .991604–1.009905. Worker completed under read-only; root exact replay preserved aggregate, no new hypothesis or independent data. FAIL/STOP, retain existing residual+geometry baseline. No actual circuit or official score claim.
