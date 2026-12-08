# Query depth and measured-panel robustness

`perturb.measurement_case(context, genes, query_by_type, scenario, level, seed)`
returns an unlabeled `InferenceCase`, a separate actual retained-query RNA
target and a complete intervention audit. Type-resolved query counts are used
only for generation and scoring. Inference receives bulk gene totals and the
allowed training reference. No original model or benchmark is replaced.

Query depth uses nested integer binomial thinning, keyed by original donor,
condition, type and gene. Random gene loss uses nested source-independent gene
priorities. Marker loss removes the largest training pooled-profile contrast
`max_type(p_gene_type) - min_type(p_gene_type)` first; it is an explicit
reference-derived ranking, not a claim that these genes are validated markers.
Both reference and query receive the same mask. All retained counts determine
the new panel RNA target, with all original types retained. Zero-depth queries
and empty sources fail without redraw; no original full-panel or cell target
is claimed. These settings are separate optional diagnostics.

`study.run` first replays all original inputs/predictions and source programs.
It refits unchanged M4, strict-free and native EMixed budgets on every distinct
intervened input, and scores outside the fitter. Identical inputs may reuse a
fit, while all query/seed/strength records remain. Aggregation is donor-first;
any failed query/seed makes that method's curve point missing. No successful
subset score or nominal confidence interval is produced. Actual data work and
scientific plots require the Slurm CLI in `scripts/measurement_robustness`.
