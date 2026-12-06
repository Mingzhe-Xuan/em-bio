# Should reference directions replicate across cells before EM uses them?

The [source-precision diagnostic](deconvolution-source-precision-results-v1.md) did not support universal extra type/donor error parameters. This next optional hypothesis concerns a different uncertainty: the common expression directions estimated from finite source cells may contain sampling variation that other cells do not reproduce. A target model can mistake those directions for supported environmental variation.

For each frozen training-donor/type group, split observed cells into disjoint halves using the existing dataset/source-donor/condition/type seed identity. Separately obtain G×D common log effects A and B by centering smoothed log counts over donors and genes, then averaging types. Define

`C_cross = (A B.T + B A.T) / (2(D-1))`.

Under independent zero-mean half errors, this excludes their independent noise contribution in expectation. This assumption does not remove nonlinear log-smoothing bias, cell selection effects or persistent technical shifts. Use the empirical positive spectrum, cap rank at the original reference rank, and retain negative mass in the audit. Thin QR gives the exact nonzero spectrum without a dense gene covariance. Positive eigenvalues are not significance certificates. Zero positive rank is explicitly ineligible.

Use this basis in the **unchanged** raw-template mixture/ECME and same-model direct MAP. Target templates remain the original full-source 0.5-smoothed profiles. Keep Gaussian prior, source panels, observed pools and selected-panel RNA source truth unchanged. No query pure-type data enter estimation. All original algorithms remain available.

Freeze two split seeds (2026120601/02) and two source-half pseudocounts (0.5/0.001), giving four variants. Each runs five target methods: cross-half ECME, same-model direct, own-gene-sign, original-reference directions with the new spectrum, and average within-half covariance directions with the new spectrum. The last two distinguish directions from prior scale. Own-sign preserves raw gene variances. These equivalences precede per-template normalization.

A cyclic donor mismatch spectrum is retained as a **source diagnostic only**. With three centered donors and identical halves, its symmetrized covariance can be a negative scalar multiple of the matched one. Forcing a positive-rank target control would require inventing directions; it would not be a valid comparison. The within-half and old-direction spectrum controls are the prespecified target comparisons.

Twenty pools × (two fresh baselines + four variants × five methods) = **440 target fits**, with **80 source covariance preparations**. Fresh strict free and original full-reference log-context ECME baselines are paid once per pool. All source attempts, split audits, matrices, target optimization traces, seeds, failures and costs are retained. Ineligible contexts produce explicit missing predictions without fallback.

For **each variant**, require full predictions, all source directions eligible, all strict-free certificates, at least 14/16 Kang and 4/4 Baron converged primary fits, same-model ECME/direct MAP agreement within 1e-6, and donor-average MSE improvements over **each** of free, old log, own sign, old directions/new spectrum and within-half directions/new spectrum in at least 6/8 Kang and 3/4 Baron donors. All four variants must pass. No seed or smoothing selection after results.

Both cohorts are development data. Cross-covariance and ECME are established methods; neither is an original algorithm contribution. Success would motivate further uncertainty modeling and independent validation, not by itself meet a top-conference novelty bar. Failure must remain alongside all earlier models.

[Frozen protocol](../../configs/deconvolution-cell-reliability-v1.json), [source estimator](../../src/emfm/models/cell_reliability/README.md), [evaluation](../../src/emfm/evaluation/cell_reliability/README.md), [Slurm runner](../../scripts/cell_reliability/README.md).

Completed: [all results and failures](deconvolution-cell-reliability-results-v1.md). All 440 target fits converged; all eight cohort/variant development gates failed.
