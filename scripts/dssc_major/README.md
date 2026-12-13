# Major DSSC comparator

`native.R` calls the pinned author `DSSC` and `cross_validation` without
changing their updates. `helpers.R` supplies exact source-profile assignment,
the equivalent rounded score helper, native masks, panel normalization and
independent objective diagnostics. Assignment works for larger clinical type
axes without factorial enumeration.

The [plan](../../configs/dssc-major-v1.json) freezes the union of the published
paper grid and author-code grid (252 candidates, five folds), plus the earlier
quick grid on the same broader finite-support panel. Paper-default PCC is the
primary selector; code-default PCC, reconstruction RMSE and positive-structure
selectors remain separate. None is selected by evaluation error.

Inputs are immutable original folds or separately pinned original analysis
cases. Native files contain reference expression and unlabeled bulk expression
only. Full tuning, fixed-parameter fit, final initialization variability and
actual inference/resource measurements are recorded separately. Clinical and
state cohorts use their actual available unlabeled query batches; singleton
biological main folds retain the declared reference-only auxiliary inputs.

No paper source is modified by these scripts. Old v1-v5 results remain intact.
