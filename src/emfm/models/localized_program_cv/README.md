# Optional localized response with held-out-gene verification

This estimator uses the existing reference and query count vector. A biological
response need not alter every expression group independently: a stable
background may coexist with one coherently responding program. The fixed
catalogue contains the ordinary count model and one-versus-background response
for each source group with at least four genes and at least four genes outside
it. Unsupported candidates are explicitly recorded; singleton marker genes
are not called multi-gene programs. Original source partitions remain unchanged.

`balanced_folds` makes one source-only gene split for both source-response and
size-matched random groups. A bipartite incidence b-matching is solved by
linear programming; total unimodularity permits an integral vertex. The result
is checked for integrality and floor/ceiling half-count balance at every node.
Every gene is retained and validated once. No query count or truth enters this
assignment. These are gene folds, not independent biological replicates.

`fit_training_models` accepts only training counts, source references and gene
positions. Each fold pays for a fresh strict-count seed, then uses uniform,
training-count and seeded Dirichlet starts. Full-query or validation-derived
seeds are forbidden. The actual likelihood and raw-count guards come from the
independent `program_profile` module; old code/defaults are unchanged.

Let s[c] be source column c's mass on training genes. The fitted training-panel
reference is phi_train[g,c]=phi[g,c]/s[c]. Training pre-response weights must be
converted to global reference-unit weights by u_global[c] proportional to
u_train[c]/s[c]. The fitted group amplitudes then transfer up to a common gauge.
Using u_train directly on held-out genes gives incorrect predictions whenever
source columns have unequal training-panel masses. Held-out probabilities are
proportional to a[group(g)] sum_c phi[g,c]u_global[c], normalized over the same
held-out genes for every candidate. Validation amplitudes are never refitted.

`select_model` uses complete two-fold proper count-weighted predictive loss.
All expected training fits must be certified; a numerical fit failure makes
the family invalid. A valid fitted model predicting zero probability for an
observed held-out count receives infinite proper loss, recorded without
clipping. A 1e-8 per-count numerical tie selects the earlier catalogue entry,
with the stable model first. No proportion truth enters selection.

After selection, independently fitted full-panel candidates report the original
post-response UMI-source fractions, including group-amplitude/type-yield
conversion. The same full fits support the in-sample-likelihood control. All
fits, unsupported candidates, scores, failures and costs must be retained.

This uses standard conditional likelihood, nuisance profiling, constrained
optimization and cross-validation. It does not establish novelty, global
optimality or biological program validity. Held-out RNA prediction may still
fail to select the model with accurate source fractions; that question requires
the unchanged benchmark and frozen donor/control gates.
