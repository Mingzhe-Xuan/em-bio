# Original known-anchor diagnostic

`fold_diagnostic(task, records, pseudocount, settings)` uses the original
CellBench task roles and genes. It pools pure reference wells at the other
three RNA amounts, fits only mixture 1 and scores mixture 2 at those amounts.
The original cache is loaded and checked in full; evaluation rows never enter
statistical computations. No skewed-composition label is used for fitting.

Controls are uncalibrated linear mixing, linear type-yield MLE calibration,
power plus yield MLE on identical counts/labels, and a generic gene-bias
balanced-anchor control. The last control predicts balanced anchors only;
it is not evidence of composition accuracy or a validated assay mechanism.

`run` requires all eight original folds. `summarize` retains failed folds and
does not print a full mean when any fold fails stationarity. Fits, all starts,
local expected information, actual source/calibration/validation IDs and
equal-well as well as RNA-weighted scores are saved. The folds share wells;
eight validation directions are not eight independent biological populations.
