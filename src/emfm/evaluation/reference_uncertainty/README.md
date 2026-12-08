# Reference donor uncertainty

Separate optional finite-cohort analysis. Input: the same complete original
Kang/Baron `InferenceCase` objects and scoring records used by the donor bootstrap.
Output: all-ones replay, every whole-donor deletion, full query refit traces,
paired MSE/RMSE effects, and prediction drift conditional on the original panels.

`study.drop_donor` removes one identity from all queries and source columns,
including both conditions. `study.run` first replays the original estimator and
EMixed, then calls an inference-only callback for every remaining query. Every
reference/program/signature is refitted. Failures remain in the full design;
complete effect ranges are null when any required fit is ineligible.

This is not the original empirical bootstrap, a nominal confidence interval, or
independent replicated cohorts. There is no successful-subset interval, changed
panel, relaxed convergence criterion, or duplicated identity to repair support.
See the [protocol](../../../../docs/research/deconvolution-completion-evidence-v1.md)
and [Slurm entry](../../../../scripts/reference_uncertainty/README.md).
