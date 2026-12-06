# Nested template/gene-context evaluation

`run_template_gene_context` uses the original raw counts, cohort, training-only
panels, sixteen full observed pools and RNA-source targets. Four optional
settings × two solvers yield 128 new attempts/rows. Zero context must replay
the old free reference in joint weights, type totals and objective. Failures
and unmet gates remain; missing zero-context replays prevent completion.

All nonzero-context settings and both solvers use the same source-likelihood-best
parent free joint fit (a fixed positive floor of 1e−8). Selection ignores target
errors and convergence gates. Thirty-two imported free fits and all original
fit cost are reported; they are not free preprocessing. Reference preparation
and complete new-attempt time include covariance and marginal-rank diagnostics.

The ordinary mean-log covariance is the primary method, frozen because it
outperformed cross-type covariance in the previous mean-reference study.
Cross-type covariance remains an ablation; its sign control preserves each
gene's prior variance. Each reported gate requires complete sixteen-pool
coverage, fourteen converged pools and six of eight donor mean MSE improvements
against both free reference and sign control. Gate reporting for an ablation
does not switch the primary method after seeing results. Same-cohort hypothesis
selection remains exploratory and needs independent validation.
