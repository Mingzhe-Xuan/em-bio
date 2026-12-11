# Independent biological application evaluation

`blend.py` converts the frozen padded reference tensor to the exact original
unaliased template axis and extends prediction arrays without overwriting any
GPGA or previous baseline. All author inference remains in the existing native
BLEND provider; clinical labels are absent from this interface.

`design.py` validates literal subject joins, computes complete-case phenotype
audits and assigns deterministic nested sample-size subsets independently of
outcomes. It accepts metadata/IDs and returns identities and audit records.
These utilities do not modify GPGA, define a new benchmark or tune a model.

`fitting.py` pools purified reference libraries explicitly (or retains actual
donor sources), chooses type-discriminating panels using reference counts only,
and calls the existing four-program MAP-EM/conditional GPGA implementations.
It retains ordinary count-mixture and nonnegative-regression controls.

`statistics.py` supplies paired donor correlations and bootstrap intervals,
covariate-adjusted correlations with residual degrees of freedom, fixed-ridge
out-of-fold flow calibration, paired prediction-error intervals and BH adjustment.
Phenotypes enter these evaluation/readout functions after composition fitting.

`refit_uncertainty.py` implements weighted subject resampling that retains the
original outer-fold role of every donor copy. It refits standardization and
the flow readout in every draw. Paired correlation differences use the same
complete-case subjects for both composition methods. Learned external-reference
features remain fixed; reference-source sensitivity is evaluated separately.

Application fitting and biological evaluation consume verified audits,
reference-only feature panels and independent clinical/flow measurements.
All donor-level observations and failed settings must be retained.
# Publication presentation

`presentation.py` selects only the qualified prespecified GPGA primary endpoint
and verifies a separate application-vector producer before staging its assets
into either manuscript. Inputs are endpoint rows, the aggregate publication
evidence bytes and the complete size/SHA manifest. It preserves the original
comparison figures and cannot select an endpoint by its observed association.
