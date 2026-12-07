# Independent-unit evidence for source gene programs

`cluster_evidence_weights(units_by_type, ids_by_type, unit_label=...)` accepts
actual unit-by-gene matrices in ragged type/source groups, with unique observed
unit IDs. Units are biological cells or explicitly technical pure RNA libraries;
one library is not a new biological donor. Duplicate identities are rejected.

For fixed unit RNA depths L_i, source gene total T and total RNA N, residuals
are s_i=Y_i-L_i T/N. Under random allocation of the observed gene molecules,
E sum(s_i^2) = T(N-T)/(N-1) * (1-sum((L_i/N)^2)). Thus unequal unit depths are
part of the molecular null. Sum observed and expected residual variation over
eligible sources, take kappa=max(1, observed/expected), and return 1/kappa for
each gene/type. The same weight applies across its donors, preserving relative
source responses. No query counts or labels enter this operation.

Without two positive-RNA units, or without molecular-null gene variation, the
precision is unestimated: weight one retains the original count criterion.
This explicit fallback is based on observable source availability, never a
benchmark name or query score. Small samples can make the estimate unstable.
Fractional inputs need explicit permission and only a working interpretation.

Weights affect only optional program learning, not reference signatures, gene
selection, physical RNA exposures, bulk likelihood or the RNA-fraction target.
The resulting composite criterion has a monotone EM surrogate; responsibilities
are not a new exact sampling posterior. Standard variance weights are not a
novel algorithm claim. Real source processing belongs in Slurm.
