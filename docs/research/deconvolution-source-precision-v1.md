# Can independent source cells reproduce type/donor differences?

The previous [count-context experiment](deconvolution-count-context-results-v1.md) passed numerical gates but failed both-cohort biological improvement gates. More source RNA made likelihood estimates more precise without reliably improving bulk composition estimates. We now test a premise before adding another EM parameter: does expression variation outside a common donor effect persist across independent cells?

For each frozen outer query-donor fold, only its training donors enter the diagnostic. Within each source donor/condition/type, split observed cells into disjoint A/B halves with full coverage. Reuse the same source-cell split across overlapping query folds. The two fixed seeds are 2026120601 and 2026120602; run both directions and source pseudocounts 0.5 and 0.001. Query pure-type profiles never enter estimation.

For training counts X[g,k,d], compare three source predictions:

1. Saturated: P[g,k,d] proportional to X[g,k,d]+a, retaining type/donor interactions.
2. Count-common: P[g,k,d] proportional to exp(b[g,k]+c[g,d]), fitted by the unchanged conditional multinomial/Poisson IPF model.
3. Log-common: project log saturated profiles onto a gene/type mean plus the average gene/donor deviation across types; normalize each type/donor library.

Score **raw unsmoothed opposite-half counts** Y by `-sum_g Y[g,k,d] log P[g,k,d] / sum_g Y[g,k,d]`. All frozen panel genes count, including training zeros. Also report KL and the validation UMI fraction on training-zero genes. Prespecified secondary scores condition on genes with at least 20 training counts; they cannot replace the primary result.

There are 20 original cases: 16 Kang donor/condition pools with seven training donors, and four Baron pools with three training donors. Across six types, two seeds, two directions, two pseudocounts and three models, retain all **17,856 scalar rows**, **160 source IPF records**, and **248 donor-level split audits**. Failures remain explicit; no fallback model is allowed. Save every IPF objective history and source attempt cost.

Repeated panels, states, types, seeds and directions are averaged within each **actual source donor**. A positive repeatability gate requires saturated prediction to improve donor-average primary loss against **each** common model in at least 6/8 Kang and 3/4 Baron donors, at **both** pseudocounts, with complete score coverage and all source IPF fits converged. Gates are frozen before actual fitting; a single setting or a supported-gene improvement cannot rescue a primary failure.

This diagnostic is conditional on the old panels, which were selected using all training cells, including both halves. It is not selection-free genome-wide validation. Both cohorts have already been observed and are development data. A positive result would support modeling persistent reference interactions; it would not establish a causal mechanism, prove that overdispersion fixes bulk fractions, or make Gamma-Poisson/EM an original algorithm. A negative result may reflect finite cell counts or sparse genes and must retain those limitations.

Implementation and exact source/parent pins: [protocol](../../configs/deconvolution-source-precision-v1.json), [source models](../../src/emfm/models/source_precision/README.md), [evaluation](../../src/emfm/evaluation/source_precision/README.md), [Slurm runner](../../scripts/source_precision/README.md). All prior models, defaults and failed hypotheses remain available for ablation.

Completed: [full results](deconvolution-source-precision-results-v1.md). Both Baron settings passed; both Kang settings failed, so the required joint gate failed.
