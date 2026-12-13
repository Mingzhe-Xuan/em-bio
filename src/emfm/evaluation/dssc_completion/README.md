# Frozen DSSC evidence completion

`remove_reference` removes every actual source cell for one original donor,
retains the complete gene/type axes and checks whole-query-donor exclusion and
at least two complete retained source donors. It supplies the original
reference-only anchor builder with the reduced, explicitly audited sources.

`deletion_summary` accepts the saved original predictions plus every planned
refit for every original condition and all three final initializations. It
reports absolute MSE/RMSE separately for fixed queries and changing cohorts.
The omitted donor's unchanged query uses its exact saved original prediction.
Missing or failed fits retain their denominator; incomplete settings have no
successful-only aggregate. Initialization variability is reported separately.

Real reference processing, native search, fitting and aggregation run through
Slurm. Source profiles, native author updates, RNA readout and original panels
are those of the completed major comparison, not a replacement model.

`display.absolute_errors` preserves the original composition/fold macro weights,
checks complete prediction axes, replays absolute aggregate RMSE, and exports
type errors and literal truth/prediction points. Missing folds and failures
cannot generate a successful-subset aggregate. Error scaling for display is
only RMSE multiplied by 100; no baseline normalization is used.
