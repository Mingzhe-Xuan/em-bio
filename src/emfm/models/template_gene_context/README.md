# Shared gene effects with type-specific reference templates

`TemplateGeneContext(counts, reference, basis, prior_precision=1)` receives a
gene × type × training-template reference and a training-only gene-context
basis. Correct each template by `exp(basis @ beta)` and normalize **within each
template**. Joint RNA weights over type/template pairs generate the bulk;
sum joint weights over templates to obtain the reported type fractions.
The model is the existing tested gene-context mixture on flattened components,
with the same Gaussian context prior and exactly the same concave context Q.
Zero context is precisely the old independent-template convex family.

`fit_template_gene_context(..., solver='em'|'direct', initial_joint_weights=None)`
performs one joint MAP fit and preserves component weights, fit histories and
gates. GEM uses type/template RNA allocations, not target pure-type anchors.
Explicit seeds are strictly positive. `likelihood_seed` chooses a parent free
fit solely by its source likelihood (then fit ID), including unmet gates and
ignoring target errors; a fixed positive floor permits EM to reactivate components.
Cost of every imported parent fit must be recorded by the evaluator.

Joint parameter rank and marginal type behavior are separate diagnostics.
`marginal_linearized_rank` tests whether linearized data-null directions change
type totals. Its ambient tangent includes infeasible boundary directions; no
global or boundary identification claim follows. Duplicate templates within a
type can make joint weights ambiguous while preserving type totals; duplication
across types can make type totals ambiguous. There is no cell-number claim and
no novelty or accuracy guarantee from nesting the free model.

Optional `ecme.py` adds `fit_strict_free` and `fit_template_ecme`, preserving
the original fit and defaults. The fixed-context convex mixture step returns
a simplex Frank-Wolfe gap and supporting lower bound `F-gap`. A mathematical
certificate can pass despite an optimizer warning, which is explicitly
reported; optimizer success with an excessive gap cannot pass. The free
baseline starts uniform and the global objective bound applies to its fixed
zero-context family, not uniqueness of weights.

ECME first increases observed likelihood over mixture weights, recomputes the
E allocation at those weights, then ascends the original concave context Q.
The model, Gaussian prior and MAP objective remain the same. Convergence
requires the original outer stationarity/objective gates plus the last inner
certificate. Inner calls, evaluations, timing, warnings and failures are
retained; costs lost to an exception are marked unknown. This uses the existing
ECME framework and is not an original algorithm claim.
