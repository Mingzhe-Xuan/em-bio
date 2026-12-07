# Type-specific program RNA amounts

`ProgramwiseRNA(counts[G], reference[G,K,D], groups[G])` allows each type to
change the RNA amount assigned to each source-defined gene-response group.
Within each group, conditional type/template expression ratios are assumed
transferable. This differs from the old shared program amplitude model, which
uses one multiplier per group across all types and one set of source weights.
All genes and the original observed-panel RNA fraction target are retained.

For group m, normalize each source reference within that group. Fit conditional
RNA-origin weights w[k,d|m] to its counts and aggregate
`RNA_fraction[k] = sum_m observed_group_fraction[m] * sum_d w[k,d|m]`.
This is not an unweighted mean of separate gene-panel estimates or a cell-number
estimate. Original native external calibration remains a separate step.

The likelihood factors into independent convex mixtures plus observed group
mass entropy. EM allocates each RNA to type/template within its observed group;
direct fitting uses exactly the same likelihood. No new optimizer claim.
Weighted Frank–Wolfe gaps bound the combined likelihood error. A numerical
nullspace check requires positive-mass groups to identify aggregated type shares
on the observed support; redundant same-type templates are allowed, cross-type
aliases are rejected. Zero-count groups contribute zero, without fabricated RNA.

`response_partition(..., mode='common'|'type_specific')` uses source references
only. Common mode reproduces old grouping. Type-specific mode retains the full
type-by-donor log-response vector instead of its cross-type mean. These are
statistical response groups, not verified pathways. Size-matched random groups
and old shared-amplitude/fixed-profile estimators are necessary controls.

The model is also equivalent to a flat mixture of normalized group-masked
signatures. Masked signatures represent RNA programs, not cells expressing only
one program. One group recovers the old full-reference count likelihood.
Conditional mixtures, gene programs, adaptive expression and EM all have prior
work; this optional hypothesis and implementation do not establish novelty.
`allow_fractional_counts=True` explicitly permits a working likelihood for the
original GSE RSEM weights; the integer default remains strict.

`readout.feasible_type_bounds` provides optional dual-certified outer ranges
over nonnegative source weights at a frozen fitted observed-support probability.
It can certify a boundary point even when the sufficient ambient-nullspace
check fails. Selected real rows give a relaxation, and dual residual/RHS rounding
margins protect the bounds; an optimizer success flag alone is insufficient.
These are fitted-mean identifiability ranges, not statistical confidence
intervals or a new model. Legacy rank checks and fit parameters stay unchanged.
