# Independent-cell state mixture

`generation.split_profiles` hash-orders original `cell_position` identities
within each query donor/type/condition. The first half estimates an independent
measured response; the disjoint second half supplies generation profiles. No
training donor is split or removed, and both query halves remain wholly outside
the reference. Sparse counts are only summed on the original panel.

`generation.make_builder` returns an explicit optional query generator for the
original fixed-RNA evaluator. Type RNA budgets remain the original integer
control budgets at all strengths; integer control/stimulated state budgets are
also fixed before gene-count sampling. The nominal mixture coordinate denotes
state RNA share, not cell fraction. Actual shares are recorded after rounding.

The generator accepts no learned labels or amplitudes for constructing response
directions. The inference context contains neither half's labeled counts nor
truth. Source counts, program fits and all method budgets are unchanged. Every
strength, seed, donor, method, and failure must survive aggregation; the old
log-interpolated mechanism experiment is not replaced.

See the [protocol](../../../../docs/research/deconvolution-completion-evidence-v1.md)
and [entry point](../../../../scripts/state_mixture/README.md). This is conditional
semisynthetic evidence from the same development cohort, not a physical bulk or
new independent donor cohort.

`summary.summarize_state_mixture` additionally validates the full donor/state/
noise/method design and invariant type RNA quotas. It reports complete five-point
trapezoidal MSE/excess-MSE areas and prediction L1 drift from each method's own
paired zero-state prediction. Any missing required point leaves an area null.
The cell-half log-response Pearson values use all original panel genes and are
descriptive measurement agreement, not program validation or population tests.

The optional strong-BLEND plan only extends the provider set. The two BLEND
settings see the same single query and original allowed training-cell metadata
through `fixed_rna_mechanism.inference`; no generator truth or held-out response
cells enter fitting. Original query hashes and six-method predictions must
replay before comparing the extended full-grid curves. No generator or estimator
defaults are changed by this configuration.

`replay.replay_original_mechanism` compares complete old/new donor producers
before the strong-control summary. All original generated arrays, query hashes,
RNA quotas, donor exclusions and cell-split metadata must match exactly. Every
old-method scientific row, including failures/nulls, must replay; prediction/MSE
numeric tolerance is fixed at 1e-10 with zero relative tolerance and differences
are recorded. Timing is excluded. Rows align by their full query/method identity,
so harmless result-file ordering does not become a different experiment.

`completion.completed_donor_layout` resolves a SHA-pinned queued producer
roster only after all original donors have successful matching job/source/
protocol identities and every artifact passes the existing validator. It rejects
missing donors, reused jobs or directories, and paths outside the task's output
and log roots. The optional deferred entry point freezes this actual layout
before invoking the same original-query replay and complete-grid summary.
