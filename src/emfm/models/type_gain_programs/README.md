# Source type gains of shared program activities

`ProgramMassSource` receives actual ragged program-by-context counts for each
type, exact context names, and explicit alignment semantics. It fits
`P[m,k,d] = softmax_m(c[m,k] + b[m,k] t[m,d])`, with a source-selected
background program. `same_donor` and `known_input_RNA_mass` denote actual
shared biological or technical conditions. A technical repeat ID is not proof
of a shared biological driver. Missing combinations carry no counts or prior.

The positive source prior adds total strength one per actual type/context,
centered on its type's smoothed pooled program mass; it is an empirical prior,
not extra observed RNA. Physical depths and the original counts remain stored.
Fractional inputs require explicit working-likelihood permission.

`fit_common` fixes all gains to one, or to another specified matrix, and fits
the resulting convex source logit model. `fit_type_gain` alternates concave
conditional logit updates, starting from common, source-log-odds SVD and random
parameters. The SVD only initializes: it is never the statistical objective.
Centering activities and scaling/sign-fixing each gain column preserve every
probability. All starts, monotonic histories, gradient checks and costs remain.

Availability requires trusted alignment, adequate coverage and nontrivial
rank-one constraints. The source Jacobian checks local gain identification up
to gauges; it is not a global or finite-sample uncertainty certificate. This
is a standard bilinear logit/association-model tool, not itself novel EM.

`predict_source` scores fixed probabilities on independent source replicates;
it never refits activities or gains using validation data. `gain_permutation`
audits whether a type permutation merely rescales/sign-flips whole gain
columns, which would leave the model family unchanged and be an invalid
negative control. All programs/genes and failed denominators must remain.
