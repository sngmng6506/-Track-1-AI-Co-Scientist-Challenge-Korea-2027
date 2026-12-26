# Task6: common-RMS model changes decisions but not established practical gain
One full-data fit per polarity and arm (800 provided WAC TRAIN rows each); exact old 25-scenario, eight-view parity zero. Compare all 15 official input contexts × 21 depth grid, same supplied FO3 helper. No hidden simulator, actual R4 artifact or claim of official score. The direct endpoint RBF lacks load or Ieff and cannot define FO3; supplied CompactNet direct CP is a separate explicit comparator.

| Fixed decision | Contexts changed vs old | Worst of prior 25 modeled mean regrets (%) | Old full/full regret (%) |
|---|---:|---:|---:|
| Old full/full | 0 | .036777 | 0 |
| Old minimax | 3 | .046068 | .001169 |
| Classical 3-total Ridge | 10 | .147792 | .097509 |
| Standard TabM | 10 | .167105 | .071647 |
| Common RMS TabM | 10 | .159196 | .069939 |
| Supplied direct CP | 14 | 1.783560 | 1.680185 |

Common RMS changes 10/15 depths, average absolute shift .07333 and max .25. The old point decision loses .031410% in the new common-RMS model's own objective; its own choice costs .069939% in the old full/full model. The 25 old correlated scenario fits favor the existing point choice; they are not independent truth. Common RMS improves old-committee worst modeled mean modestly vs standard TabM (.167105→.159196%) but remains over 4× old .036777. There is no evidence to replace the old provisional Task6 file, nor a defensible reason to keep optimizing endpoint accuracy alone. All 15 official contexts lack direct support, true continuous/hidden optimum unknown. STOP WAC prediction-only work and defer Rs inverse calibration. No adoption.
Initial launch syntax/metadata-key fix (literal diagnostic key uses hyphen, not underscore) made before any result aggregate; same fixed recipe, no scientific parameter changed. One standard arm partially computed before metadata-key failure; repeat not independent.
