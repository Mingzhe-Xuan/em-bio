# Reference shared-context decomposition

`decompose_reference(reference)` accepts positive gene × type × training-donor
templates. Let `R` be log profiles centered over donors and then over genes;
`c[g,d]=mean_k R[g,k,d]`. Return raw templates unchanged, residual templates
`softmax_g(log(reference)-c)`, and a negative control subtracting a fixed cyclic
donor permutation of `c`. The control preserves the multiset of common donor
changes while breaking their correspondence to each template.

Motivation: a donor-wide environment is already represented in raw templates.
Allowing each type to choose different raw donor templates while also adding
a bulk-wide context may count common changes twice. Removing `c` from templates
and representing it once through the original raw-reference context basis is
a testable new model hypothesis. Type-specific deviations remain. Normalizing
each template is essential; the resulting weights are RNA fractions.

Use the existing `TemplateGeneContext` and optional ECME/direct solvers with
these alternative references. Learn the basis from **raw**, not residual,
references. The old raw family, covariance, Gaussian prior and solver defaults
are preserved. The residual family is not asserted to contain the raw family.
Separate residual-fixed, own-sign and mismatched-subtraction controls are
required; this module alone proves neither biological mechanism nor novelty.
