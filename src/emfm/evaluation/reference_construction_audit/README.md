# Fixed-panel reference construction audit

This is a diagnostic control, not a new biological method. Finite reference
libraries receive different relative shrinkage from a fixed per-gene prior.
The audit distinguishes that effect from target/reference expression mismatch.

`reference_profiles` takes donor x gene x type aggregated counts, normalizes
each donor with an explicit per-gene or total Dirichlet prior, then averages
donors equally. It reports the prior fraction in each actual source library.

`run_reference_audit` takes the raw input, original protocol and immutable
original screen records. It rederives the same training-only gene positions,
checks every original pool/UMI truth, and replays the matched fixed baseline.
Three training-only smoothing settings and a separately flagged same-donor
oracle use the unchanged EM/direct solver with identical budgets and gates.

The oracle uses held-out pure-type expression and cannot enter a deployable
ranking. It tests whether fixed-panel mixture information can recover the
target if reference mismatch is removed. All failures and full denominators
are retained. No new gene set or target is chosen by the observed accuracy.
Changing gene panels also changes conditional UMI shares; this audit keeps
the old panels/estimand and makes no cross-panel RMSE comparison.

Actual processing, fits and scoring run on Slurm. Local tests use tiny sparse
fixtures. Original reference normalization, models and defaults are unchanged.
