# Condition-specific shared gene context

Optional model; all previous models and defaults remain available. Input to
`context_bases` is a positive normalized gene × type × **training donor** tensor.
It cannot receive target observations. Donor-centered and gene-centered log
profiles yield two covariance estimates: covariance of the cross-type mean, and
cross-type residual products with same-type products removed. The latter assumes
type-specific noise is uncorrelated across types; correlated biological changes
can violate that assumption. Retain the positive spectral part, at most D−1
directions. Record negative spectrum rather than treating it as absent evidence.
The gene sign control preserves each gene's marginal nuisance variance exactly.

`GeneContextMixture(counts, mean_reference, basis, prior_precision=1)` constructs
type-normalized profiles `phi[g,k](beta) ∝ reference[g,k] exp(basis[g] @ beta)`.
RNA fractions are defined **after** each type profile is normalized. A standard
Gaussian prior on beta gives a training covariance prior on log gene effects;
the per-read penalty is `||beta||²/(2 sum(counts))`. There is no cell-number claim.

`fit_gene_context(..., solver='em'|'direct', settings=...)` returns fractions,
coefficients, all posterior-objective history and final convergence gates.
GEM updates read-source fractions exactly and makes one ascent step on a concave
context Q. Direct optimizes exactly the same MAP objective. Rank zero delegates
the old solver without changes. Simplex Frank–Wolfe and context-gradient gates
are required; local data-Jacobian rank excludes the prior and is not a global
identification certificate. Gene correction and EM have existing precedents;
this implementation alone carries no novelty or efficacy claim.

Optional `initial_weights=None` and `initial_coefficients=None` preserve the
uniform/zero legacy initialization. Explicit weights must be strictly positive
and sum to one; coefficients are finite real coordinates of the matching rank.
The template extension uses these to start both solvers from the same source
likelihood-selected free joint fit, retaining its complete preparation cost.
