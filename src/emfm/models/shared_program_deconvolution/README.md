# Shared response hypothesis for deconvolution

This independent model couples cell-type expression changes through one sample
response parameter. It preserves the original fixed-reference count mixture.
The biological hypothesis is a common immune exposure with type-specific RNA
responses learned from paired reference samples. It does not treat unrelated
reference states as independent choices for each type.

`ProgramReference(baseline, stimulated, family=...)` takes paired, positive,
column-normalized profiles on one gene/type axis. `log_linear` interpolates
log profiles; `shared_convex` interpolates profiles. These are alternative
model assumptions. `PreparedProgramMixture` accepts one count vector.
`fit_program_mixture` provides exact source-allocation EM and same-likelihood
SLSQP controls with shared initialization/domain/stationarity checks.

The response M-step is a one-dimensional concave maximization solved at a
boundary or by a derivative root. Every EM observed objective is retained and
checked. Fixed response bounds reproduce the corresponding fixed reference.
The local tangent information diagnostic detects certain activation/composition
ambiguities; it is not a global identification theorem or confidence interval.

Outputs estimate RNA/read contribution. Cell-number proportions require
separate RNA-yield calibration. Integer input has a conditional multinomial
likelihood; fractional input is explicitly reported as a weighted log score.
No real-data superiority, novelty or FM replacement is established by this
prototype. Real data must be processed/fitted on Slurm; local tests are tiny.
