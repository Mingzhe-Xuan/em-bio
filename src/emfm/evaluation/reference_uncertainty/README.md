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

`strong_blend` is an optional extension on exactly the same original contexts.
It reuses completed M4 refits only after matching every context's raw reference,
pooled-signature hashes and whole-donor exclusion audit. Both native BLEND
settings first reproduce the original full-reference predictions. They then
refit every reference deletion, using donor/type sums equivalent to the native
`grouped_reference` input. No truth enters that interface. Both fixed-original-
query and whole-cohort effects retain all donors, failures and both signs.
Original estimators, prior analysis scripts and their outputs remain unchanged.

`strong_collection.validated_effects` checks all original query/deletion/method
rows, recomputes simplex MSEs and both estimands, and rejects altered weights,
missing or duplicate units, success-only ranges and unsupported interval claims.
`plot_effects` shows both original cohorts, both estimands and every omission,
including failures, for each native BLEND setting. Real collection and plotting
use the separate Slurm-only entry point after both pinned producers finish.
