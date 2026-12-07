# Source count evidence for gene response programs

`ConditionalPrograms(counts_by_type[K][G,D_k], groups=4)` receives the actual
source counts. No duplicate padding is evidence. For integer Poisson counts
with exposure E and gene/type baseline alpha, conditioning on each gene/type
total removes alpha. Genes in a program share a type-specific conditional
source allocation `pi[m,k,d] proportional to E[k,d] exp(beta[m,k,d])`.
Gene program responsibilities retain RNA count evidence, rather than treating
every log fold change as equally precise. Opposite responses in different
types remain distinct. This is gene grouping for deconvolution, not cell typing.

`fit_programs(model, [(name, labels[G]), ...])` performs source-only MAP EM.
The explicit Dirichlet log prior has exponents `profile_prior*E/sum(E)` and
`weight_prior/M`, hence exact M updates are smoothed weighted RNA totals.
Exposure-centered smoothing defaults to total strength 1; this is a stated
prior, not extra observed counts. The nonconvex objective, all fixed starts,
monotonicity, parameter convergence and empty hard programs are audited.
The selected **converged** start maximizes source log posterior. A lower
unconverged point is retained but cannot silently become a qualified fit.

Every gene is retained; a zero-source-count gene carries only program-prior
membership evidence. Hard MAP grouping is explicit and fails on an empty
program, without repair. Source programs are not verified biological pathways.
Fractional RSEM counts require explicit permission and define a working
weighted criterion; exact Poisson/multinomial sampling claims do not apply.

`source_prediction` evaluates independent source cells/libraries on frozen
gene responsibilities and profiles. Validation RNA depth enters only as an
observed exposure offset; validation counts never determine training groups.
It reports hard-group and soft-predictive scores, with multinomial coefficients
omitted equally for compared methods. These are mechanism diagnostics, not new
benchmarks or proof of accurate bulk RNA deconvolution. Overdispersion may
invalidate the pure sampling premise and must be reported.

Conditional multinomial mixtures, gene programs and EM have extensive prior
work. This optional hypothesis has no novelty or foundation-model victory claim.

Optional `evidence_weights[K][G]` applies positive weights at most one only to
source program evidence. Physical source exposures and the objective's RNA
denominator remain the original raw counts; the result is a composite working
criterion, not an exact new sampling likelihood. Default `None` is unchanged.

Optional `collapse_uninformative=True` marginalizes zero-source-count gene
labels from the weight update, preserving the same observed MAP objective.
Both augmentations initialize at the original identical parameters. Zero genes
remain in the bulk panel and retain prior-only membership; no empty group is
repaired. Default `False` preserves the original EM. The independent settings
and frozen ablations are described in the source-unit research protocol.
