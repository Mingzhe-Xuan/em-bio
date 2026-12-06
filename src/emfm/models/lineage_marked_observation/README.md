# Optional marked observation kernel

This independent module models known additional loss that differs by observed
early cell state. It preserves the existing unmarked mixture and its defaults.
Inputs are retained per-state counts, source component weights, geometric total
shapes, multinomial mark probabilities and retention vectors. Outputs are exact
component observation masses, target-filter probabilities, component posterior
weights and conditional expected lost counts.

The source total is `minimum + Geometric(b)`; conditional on that total, marks
are multinomial. Only target observations whose total is at least `minimum`
are accepted. Component masses are not separately normalized before combining
source weights. Impossible observed marks at zero retention fail explicitly.

This is a tested likelihood kernel only. It does not fit an EM model, recover
physical capture, validate original missing identities, compare FMs, or establish
novelty. The derivation, biological motivation and planned falsification are in
`docs/research/lineage-state-dependent-observation-hypothesis-v1.md`.

`bounds.two_component_retention_envelope` computes the sharp model range of a
two-component posterior when each retention probability belongs to a declared
box. A linear-fractional ratio is optimized by scalar bisection and coordinate
corner choices, without enumerating all vertices. Returned witnesses can be
checked with the ordinary posterior. Numerical tests compare every vertex for
small dimensions. This is not a confidence interval, does not include fitted
parameter uncertainty and does not certify floating-point interval arithmetic.
