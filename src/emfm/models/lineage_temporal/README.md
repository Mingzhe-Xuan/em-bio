# Optional temporal full-operator moment control

This independent control leaves all previous EM/operator defaults unchanged.
`fit_temporal_moment_control(operators, lags, settings=TemporalMomentSettings(...))`
accepts two positive `(2,2)` observed operators from a shared early time and two
increasing positive lags. It uses all four within-row log-odds, retaining the shared
early capture nuisance that a cross-ratio-only estimator discards.

The gauge `A=[[delta,k],[k,-delta]]` removes common growth and balances the two
off-diagonal entries by a constant diagonal similarity. It does **not** assume
physical switching is symmetric. Unknown type capture may differ at each time;
the early capture ratio must be common to both operators. A single constant
two-state linear generator and correct destructive-sampling operators are required.

Output includes every fixed-start optimization, residuals, evaluation counts,
boundary/ambiguity failures and a conditional spectral gap. Search bounds, fixed
starts, budget and numerical ambiguity tolerances are explicit settings. There is
no truth-based start or oracle fit selection, count likelihood, confidence interval,
certificate of global optimality, or recovery of individual physical switch rates.
The residual alone is not a calibrated test of constant dynamics.

See [experiment module](../../../../scripts/lineage_temporal/README.md).
