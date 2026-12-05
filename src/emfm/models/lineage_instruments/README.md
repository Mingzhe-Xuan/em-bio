# Optional bounded clone instruments

`bounded_clone_pairs(early, late, settings=InstrumentSettings(...))` accepts aligned
nonnegative integer `(clone, state)` counts and returns G/H instrument sums plus
contribution/concentration diagnostics. Known one-hot states only are implemented.

For `f_c(X)=X/(c+T)` with `f_c(0)=0`, the cross table uses denominator `c+T`; the
early distinct-cell table must use **c+T-1**, since the sampled cell is removed
before evaluating its sisters. Rows T<2 contribute zero to G, including c=0.
This yields the same conditional population propagation identity under independent
destructive sampling, without requiring a clone-size prior. A same-denominator
reweight and intersection selection are explicit negative controls.

Settings expose c, denominator, clone selection, state model, capture, physical
harvest and common-mean assumptions. The declared negative-control assumptions
disable the identity claim; they do not certify a mechanism from the arrays.
No clipping of
negative eigenvalues or existing fitter/default change is used. Diagonal sums are
computed as `X*(X-1)` directly to avoid cancellation, rather than clamping outputs.
Per-clone G/H total mass is at most early/late cell count, so a few large clones
contribute linearly instead of quadratically. The concentration index is a descriptive
quantity, not a calibrated effective sample size or standard error.

No new finite-sample superiority, calibrated inference, biological mechanism or
novelty is established. Missing states, changing dynamics, dependent capture and
unknown arbitrary type capture still require their original assumptions/targets.
See [derivation](../../../../docs/research/lineage-bounded-instruments-hypothesis-v1.md).
