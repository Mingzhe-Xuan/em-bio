# Optional clone observation operator

This independent prototype leaves the original EM, cell-pool and lineage-moment
modules unchanged. It accepts aligned `(clone, 2)` nonnegative integer count
arrays at two times. Rows must be the union of observed clones; do not prefilter
to clones present at both times. No RNA expression or pretrained model is required.

`clone_pair_matrices` returns the early distinct-cell Gram and cross-time pair
sums. `fit_clone_operator(early, late, delta, settings=OperatorSettings(...))`
returns JSON-compatible matrices, diagnostics and a conditional relative spectral
gap. All count and pair matrices are uncentered. An indefinite factorial Gram is
allowed if full rank. Zero/all-time-singleton clones contribute no corrected pairs.

Optional settings retain the uncorrected ordinary-regression control and the
intersection-only selection control. Fixed unknown type capture bias allows only
the relative spectrum; the physical state generator is then absent. Arbitrarily
changing type bias, latent emissions, more than two states and unknown log branches
are explicitly unsupported. Common absolute growth is not inferred from these moments.

The biological assumptions are linear independent-cell dynamics, destructive early
sampling, exogenous type/clone-uniform thinning at each time, a common propagator
and stable known states. The fitted off-diagonal log is a physical switch rate
only under within-state birth plus unary switching. Numerical rank/condition/log
checks are not confidence intervals. There is no hidden ridge, eigenvalue clipping,
positive projection or failure fallback. `ok_conditional` assumes the hypothesis;
it does not certify it from data. Control settings intentionally violate the
corrected model and cannot be interpreted as identified physical generators.

See [derivation](../../../../docs/research/lineage-observable-operator-hypothesis-v1.md)
and [finite-sample plan](../../../../docs/research/lineage-operator-finite-v1.md).
Existing CoSpar/CLiNC and classical spectral methods overlap substantially;
this prototype is not an established novelty claim or an EM solver advantage.

`scaling_invariant.two_state_scaling_invariant` is an independent optional readout
for positive operators under arbitrary two-time type capture scales. The default
reports the association log-odds and a conditional population spectral-gap lower
bound; it does not report the general true gap. Only explicit
`ScalingInvariantSettings(diagonal_structure='equal_generator_diagonal')` enables
the point readout. See [derivation and counterexample](../../../../docs/research/lineage-capture-scaling-invariant-v1.md).
This does not change `OperatorSettings`, `fit_clone_operator`, or their defaults.

`scaling_invariant.two_lag_scaling_gap(C1, C2, delta1, delta2)` is a separate
exact-identity prototype for two lags in a 2:1 ratio under the same constant
two-state generator. It does not require equal generator diagonals and permits
arbitrary positive type capture scales at all three times. Only bounded matrix
fixtures have been checked; there is no finite-sample or real-data validation yet.
An irreversible zero-coupling model does not supply the finite association needed
by these invariant formulas. Numerical success never establishes state closure,
sampling design, reversibility or constant dynamics from the observed data.
