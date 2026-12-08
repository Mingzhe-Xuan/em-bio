# Reference depth versus actual donor support

This optional Kang/Baron diagnostic keeps the original gene panels, held-out
queries, RNA truth, M4 estimator, source priors and native EMixed budget.
`perturb.py` makes nested integer binomial reference thinning, keyed by original
gene, type, condition and source donor. Overlapping folds share a perturbation;
five technical seeds do not add biological donors. No cells are subsampled.

Actual-donor removal instead uses one cohort-wide donor priority per seed,
excludes the entire query donor, and retains at least two distinct references.
It does not duplicate donors or increase their counts. Empty type/donor sources
are audited and never redrawn until a fit succeeds.

`study.py` first actually refits and exactly replays the original predictions,
then relearns references/programs and refits the unchanged primary, raw-free
and author EMixed estimators. Identical deterministic inputs reuse only fresh
fits. Every original query and technical seed remains in each point; any failure
makes that method's full RMSE null. Conditions/seeds are averaged within donor
before cohort aggregation. All real aggregation, fitting, scoring and plots
require Slurm. Local tests use artificial counts only.

This does not cover cell scarcity, missing genes, technical-library benchmarks,
query thinning or a new biological state; those remain separate analyses.
