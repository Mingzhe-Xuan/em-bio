# Source fraction risk

`inner_donor_cases(training_counts[D,G,K], training_donors, excluded_query_donor=..., pseudocount=...)` uses existing typed training counts on the unchanged outer panel. Each source donor becomes one internal query, and all its cells are excluded from its reference. The known target is that donor's actual panel UMI contribution per type, not cell counts. Reference columns are re-smoothed after exclusion. The outer query donor must be absent; neither outer query expression nor truth is an argument.

`select_source_risk(records, candidates, expected_donors, tolerance=1e-12)` chooses minimum mean type-fraction MSE, weighting biological source donors equally. Every frozen candidate/donor pair is mandatory. One failed candidate invalidates selection; failures cannot be discarded. Ties prefer the supplied, frozen candidate order. It does not accept outer truth, expression, or model likelihood.

This is a standard internal cross-validation diagnostic, not a new statistical estimator or independent benchmark. Panels were selected from all outer training cells before inner splits; claims are conditional on those fixed panels. Source donors share the same condition as their outer case, while the whole outer query donor remains excluded from both conditions. The finite family consists solely of existing estimators, with post-response RNA shares preserved.
