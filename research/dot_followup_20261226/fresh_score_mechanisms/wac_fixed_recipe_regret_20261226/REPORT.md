# Task6 fixed WAC recipe regret variability diagnostic (2026-12-26)

Compared full-data point choice and per-context minimax grid regret using **existing** frozen offset_RBF nominal checkpoint and the same previously calibrated restricted depth residual recipe (full WAC TRAIN bank plus four historical 640/160 folds). Pre-output lock: 5 fits per polarity, Cartesian 25 deterministic n/p fit combinations, 15 public official reference input contexts, official baseline 21 depths [0,1] with lower-grid index ties. No new nominal training, extra simulator labels, truth evaluation, new MC, or output candidates. Prior 8 held cells exactly reproduced (56/56 gates, max metric difference 0). 7,875 positive finite modeled helper delays. The committee fits are overlapping and not independent draws nor calibrated uncertainty. All 15 contexts previously unsupported, no matched true fixed-geometry depth interventions.

For each modeled scenario s and context i, regret r(s,i,d)=100*(tpd(s,i,d)/min_d tpd(s,i,d)-1). Primary chooses each full/full optimum. Per-context minimax chooses argmin_d max_s r(s,i,d). Compare maximum over s of the scenario's fixed 15-context mean, consistent with the official aggregation structure but not its hidden simulator. Predeclared provisional gate: >=.05 percentage-point reduction in worst scenario mean, robust worst mean <=.3%, full/full mean price <=.3%, prior held parity, no adoption regardless. .3% is the documented hidden loss score endpoint, not an uncertainty guarantee.

| Metric (%) | Full/full point choice | Per-context minimax |
|---|---:|---:|
| Worst scenario mean | .03677708 | .04606843 |
| Mean across scenario means | .01225916 | .00823084 |
| Full/full model mean price | 0 | .00116938 |
| Worst individual context | .31894190 | .31894190 |
| Contexts with worst regret <=.3% | 13/15 | 14/15 |

3/15 choices differ; 12/15 have variation across the model committee. Worst scenario mean worsens .00929135 pp, so material gate FAIL despite local and average improvements. Independently replayed via regularized normal equations and scalar loops (difference <1e−12 for reported means). Mean per-context max .07254792→.05850978% improves by construction, but a single scenario’s mean over all contexts is not the mean of each context’s separately maximized scenario. Do not retrofit a different objective after observing results. Preserve R4, no provisional CSV and same family STOP. Actual official continuous optimum and scoring unknown; no claim of real FO3 improvement. Reproduce via python -B audit.py from authorized workspace. Existing source, checkpoint, WAC TRAIN only; aggregate output safe.
