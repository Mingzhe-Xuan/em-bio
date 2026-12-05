# Evaluation

`distributions.py` provides sliced Wasserstein-1 distance on a training-defined
continuous space and held-out mean errors. Projection directions and Monte
Carlo seeds are shared between methods. Distances describe sampled expression
distributions; they are not distances between individual causal trajectories.

Projected distances do not establish full-transcriptome distribution accuracy.
Gene-mean error is measured separately after inverse projection. Independent
replicates, not cells, determine the strength of biological replication claims.

## Centered distribution diagnostic

`centered_sliced_wasserstein` subtracts each sample set's own mean before the
same projected Wasserstein calculation. It separates translation error from
shape error. This uses the observed held-out mean as part of metric evaluation;
it does not create a test-mean-corrected deployable predictor. Always retain the
original distribution distance and mean error alongside it.

`prediction.py` evaluates three restored-model RNA sample sets in the saved
training PCA space, with exact output-gene identity checks. It reports the same
SW1/shape/mean endpoints as the statistical benchmark; Monte Carlo variation
across draws is not a biological confidence interval. Task-smoke outputs are
excluded from comparison by the separate evaluation entry point.

`moments.py` separates mean shifts from observed covariance errors: trace ratio,
eigenvalues, effective rank and Frobenius error. Degenerate references have
explicit undefined ratios. These are observation-space diagnostics, not an
estimate of biological variability after removing count-measurement noise.
`diagnose_state_predictions.py` reads only completed, independently evaluated
forecast artifacts and also records gene zero fractions; predictions are unchanged.

`calibration.py` fits one global covariance-trace scale from observed training
conditions, weighted equally across doses. It preserves each predicted cloud's
mean and never takes query RNA or covariance. This is a standard statistical
baseline to challenge variance miscalibration, not a novel algorithm or a
biological-noise decomposition. Keep original and calibrated forecasts separately.

## Replicate aggregation

`replicate_distribution_scores` evaluates each recorded replicate label against
the same conditional prediction draws and gives the labels equal weight. It
reports point scores and generation Monte Carlo variability, without claiming
biological confidence intervals or independence of source labels. Legacy
payloads without replicate labels retain their original metric outputs. The
statistical and State adaptation entry points share `selection_score`; choose
`--selection-metric replicate-macro` explicitly for new labeled protocols.
`rounding.shared_rounding_mse_bounds` gives exact MSE-difference extrema for
three-part nominal labels with a shared per-composition, sum-zero perturbation
bounded by delta. Wells and folds share the physical composition truth. This
evaluation-only sensitivity keeps predictions/calibration fixed and does not
estimate biological or pipetting uncertainty.

`platform_summary.summarize_platform_scores(rows)` accepts scalar scores only and requires the complete declared2880-row grid (four families, all fixed views/controls, five allocations and160 targets per method). It validates axes, query counts, match flags, MSE/RMSE and calibration invariance of raw count predictions. It reports square-root equal-fold mean MSE for every reference/calibration condition and both query directions, five allocation values/ranges and paired point-estimate wins. Allocation ranges and technical folds are not biological confidence intervals; fixed views remain visible alongside training-selected views.

`native_pseudo_results.audit_native_pseudo_results(receipt, output, plan, persistent_reserve=..., device='cpu')` independently replays every fixed and selected cancer104M pseudo-control head on the original measured features, reconstructs training-only calibration, and recomputes all original six/eight-fold query metrics. Original producer and measured/native parent manifests must match an immutable previously packaged archive whose full SHA was recorded before viewing the new outcomes. All publisher assets, source artifacts and numerical heads are rehashed in Slurm. The small lossless output contains every prediction, role, selection, calibration, recipe, numerical audit and a complete retained-source SHA index. Large heads/features remain unchanged on the persistent server: this is complete audited prediction evidence, not a complete local deployment/checkpoint backup. Full SFTP archive/member SHA verification is required before adopting scores. Prediction tolerances remain 1e-6 and metric tolerance 1e-12; scope reduction or changed tolerances refuse.
