# Coupled context fraction screen

`run_context_deconvolution(counts, metadata, baseline, plan, frozen, output)` preserves the complete original donor exclusion, condition, gene positions, observed pools and conditional RNA/UMI target. Target type labels are used to **construct and score** the observed pseudobulk only; the fit receives the pooled counts and other donors' references. The original uniform predictions/objectives must replay. This is observed-cell pseudobulk, not physical bulk or independent cell-number ground truth.

The screen retains uniform means, globally shared context, each nonzero type-dependent cyclic column shift, prespecified lineage groups and the unrestricted flat joint family. All run with EM and direct likelihood optimization. Every attempted fit/prediction, gate failure and objective trace remains. Per-donor MSE differences use eight biological units; cyclic shifts are controls, not extra biological replicates. Each type's reference set and the free family remain unchanged by shifting.

The unrestricted convex-family supporting-hyperplane bound applies to every shifted/grouped candidate. Report its gap as an optimization error **upper bound**, never a biological error or proof of a unique solution. No bound is reported when both free fits fail before returning parameters. No true target proportions select the optimizer or model parameters.

The hypothesis was selected after eligibility results on these same eight donors. This is exploratory mechanism translation; independent validation, SCDC/BLEND and other native near-neighbor comparisons remain necessary. No novel-algorithm or foundation-model victory claim follows from this screen. The entry in `scripts/context_deconvolution` validates parent SHA/status and requires Slurm.
