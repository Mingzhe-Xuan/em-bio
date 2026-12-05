# Paired uncertainty for fixed released-count predictors

This optional evaluator preserves the previously fitted models, selected K,
predictions, and pilot defaults. `core.py` accepts paired barcode ids, observed
outcomes, and predictive log probabilities. `paired_delta` requires exact paired
cohorts and returns NLL(first)-NLL(second); negative favors the first method.

`cluster_counts` draws a fixed number of multinomial bootstrap vectors over
unique global held-out barcode ids. `ClusterResampler` reuses each vector across
all domains, retention levels, technical masks, and method comparisons. It never
resamples task rows or repeated masks independently. A group's weighted mean
requires a positive denominator. An empty denominator yields a missing draw;
all aggregates requiring that group also remain missing. Draws are not replaced
or imputed. `aggregate` averages aligned risk vectors, and `interval` reports the
point estimate, requested/valid/invalid counts, percentile interval, and the
descriptive fraction of negative draws.

Intervals are conditional on fixed trained predictors, selected hyperparameters,
the observed task domains, and the released barcode cohort. No model is refitted
and K selection is not repeated. Global barcode resampling assumes the barcode
clusters provide an appropriate empirical sampling unit in these fixed domains;
it does not create independent cultures, quantify training variation, establish
external biological replication, or produce a hypothesis-test p value.

The Slurm-only entry and frozen input/output contract are documented in
[the study script](../../../../scripts/lineage_count_uncertainty/README.md).
