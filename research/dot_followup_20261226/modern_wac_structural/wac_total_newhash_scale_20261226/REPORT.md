# Common-RMS scaling on fixed unused geometry-hash partitions: matched ablation
Prelocked exact Huber256 recipe, identical initialization and minibatch seeds, architecture, optimizer, train rows and geometry scales. Only physical log-total residual target scaling changes: per-target train SD (control replay) versus one shared train-only RMS of the three SDs. Huber beta .5 then uses a common physical log-total cutoff/penalty; target representation/rescaling and implied weighting/cutoff change together, not isolated gradient weighting or exact endpoint-relative loss. Both arms predict 3 log-total Rs/Cint/Cside residuals; frozen carrier, nominal shares, intrinsic coordinates, depth anchor and finite/physical closures unchanged. Exact prior four fixed new geometry-hash panels (2 n/2 p, 640/160) replayed; already examined with standardized control. No inner or held selection, no new labels or external weights. Replayed standard and prior comparator parity exactly zero.

## Actual observed endpoints across four held partitions
| Model | Ion MARE (%) | Ioff log MAE |
|---|---:|---:|
| Per-target standardized TabM | 0.070096 | 0.000271407 |
| Common-RMS TabM | 0.059952 | 0.000271976 |
| Matched 3-total Ridge | 0.074203 | 0.000271287 |
| Original restricted Ridge | 0.250808 | 0.000271780 |
| Direct endpoint RBF | 0.050010 | 0.002959520 |

Common RMS relative to matched standardized TabM: Ion MARE -14.47% and Ioff log MAE +0.210%. Against same-target conventional Ridge -19.21% / +0.254%; against direct RBF +19.88% / -90.81%.

| Panel | Standard Ion (%) | Shared Ion (%) | Relative Ion change | Standard Ioff log MAE | Shared Ioff log MAE |
|---|---:|---:|---:|---:|---:|
| n_newhash0 | 0.067454 | 0.064709 | -4.07% | 0.000247624 | 0.000247305 |
| n_newhash1 | 0.076770 | 0.072421 | -5.67% | 0.000275927 | 0.000276944 |
| p_newhash0 | 0.069300 | 0.053121 | -23.35% | 0.000233639 | 0.000234580 |
| p_newhash1 | 0.066860 | 0.049556 | -25.88% | 0.000328437 | 0.000329074 |

Shared scaling improves Ion on 4/4 panels, including both polarities. This agrees directionally with the separate historical eight-view scaling ablation, whose matched pair also showed Ion benefit. Ioff worsens slightly on three of four panels; therefore this is not joint endpoint superiority.

## Gate and interpretation
Overall FAIL. Treatment vs original controls: 2/4 pooled mandatory and 33/36 per-panel no-harm checks. Treatment vs same-target Ridge: 1/2 pooled and 28/28 no-harm. Matched scale treatment vs standardized: 1/2 pooled and 28/28 no-harm. Ion gain passes every pooled 3-total/standard scale comparison, but required Ioff gain fails and direct RBF remains better Ion. No adoption or further held-driven tuning. All four completed, identical target SDs verified and shared applied scale equals RMS exactly; all old comparator metrics parity zero, physical closure/positive current checks pass. Multiple previously observed overlapping TRAIN views; same newhash partitions already examined with control, earlier views overlap each new held set 20–39 of160 rows. This is a fixed matched exploratory followup, not fresh independent confirmation. No physical/actual circuit performance guarantee, design/depth choice, hidden score or global model-family claim. CP-derived Ieff/delay are proxies.
Logged two-arm neural training ~20.49s. Safe source/lock/aggregate/report only; no private row data, coordinates, trained weights or binding checkpoint.
