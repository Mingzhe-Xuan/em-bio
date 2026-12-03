# Initial experimental protocol

Status: exploratory. No observed model-comparison results informed this draft.

## Objective and claim boundary

Test whether a constrained EM-fitted distribution model can replace an
appropriately adapted pretrained-model pipeline on a consequential biological
prediction task while reducing measured compute and preserving accuracy.
EM is an optimizer; the statistical model and the pretrained representation
are separate axes. A successful comparison does not prove that EM is generally
superior to deep learning or that mixture components are biological mechanisms.

## Initial task

Predict the distribution of sampled A549 transcriptomes at an unmeasured
encoded drug dose from other measured doses. The pilot uses all four drugs and
reports each separately, including failures. Within-range interpolation and
out-of-range extrapolation are separate tasks. Primary identity/hash QC follows
the original authors. Zero-dose controls retain drug and solvent provenance.

Hold out whole dose conditions. A second split trains on plate A at other doses
and predicts plate B at the withheld dose; reverse direction is reported later.
PCA, scaling, gene selection and any learned preprocessing use training cells
only. Shared preprocessing is charged equally to methods; changing the output
representation changes the task and must be documented.

The pilot is used for method development, not confirmatory statistical claims.
After development, freeze hyperparameters, endpoints and exclusions before
testing independent data. Keep a record of all tried model families and datasets
so a discovered favorable case is not presented as an unselected universal win.

## Statistical comparators

- Zero-dose empirical distribution as a no-change control; a result tied with
  this baseline does not demonstrate meaningful perturbation prediction.
- Nearest measured dose's empirical distribution.
- A convex mixture of adjacent empirical dose distributions on the same
  log-encoded dose axis, retaining observed heterogeneity.
- Single-component dose regression.
- Conditional mixtures with two or three components and dose-dependent gating.
- GPerturb, with its original implementation migrated and validated separately.

Compare equivalent probability models fitted by direct optimization when
attributing an advantage specifically to the EM solver.

## Pretrained-model comparisons still to establish

Require at least two task-compatible pretrained-model pipelines, including a
released perturbation predictor where a fair dose-conditioning recipe exists.
Inspect input contracts, checkpoints, pretraining overlap, reconstruction space
and fine-tuning choices. Compare frozen representations with a matched readout
as a separate question from comparing full perturbation pipelines. CPA and
chemCPA are relevant deep baselines but are not automatically foundation models.
No unsupported model will be assigned a fabricated dose interface merely to
count it as a defeated foundation model.

## Evaluation and computational cost

Pilot endpoints: held-out mean response error, marginal quantile/distribution
error, and multivariate projected distribution distance in a training-defined
space. Report representation limitations and per-condition cell counts.
Population-tail endpoints require sufficient reproducibility and sample size;
extreme rare-state estimates are not primary endpoints at this stage.

Aggregate equally over drug-dose experimental conditions, not by cell count.
Report uncertainty at the experiment/condition level. Failure to reject a
difference does not establish equivalence; a noninferiority margin must be
scientifically justified and frozen before confirmatory evaluation.

Measure cold and cached workflows separately: preprocessing, embedding
extraction, adaptation/training, prediction, CPU/GPU hardware, wall-clock time,
peak RAM/VRAM, seeds, and hyperparameter-search cost. Download latency is not
model compute. Published weights may be reused; we do not charge a competitor
for reproducing its original foundation pretraining.

## Continue, revise or reject

Continue only if held-out response structure is reproducible and the statistical
model can compete with strong simple baselines. Lack of an advantage is a
recorded negative result. If the dose task fails, diagnose whether the cause is
insufficient signal, model misspecification, unfair task alignment or baseline
strength before selecting a different real biological problem.

Final success requires verified accuracy and efficiency comparisons to relevant
pretrained pipelines, external replication, mechanism/ablation evidence, a
current related-work audit, and a coherent paper argument. Pilot code or a
synthetic numerical success alone does not meet the user's goal.

## Exploratory revision after the first real negative results

The first polynomial conditional mixture loses to empirical dose distributions
overall. BMS diagnostics show that higher training likelihood can coexist with
worse held-dose mean/shape errors. This motivates a distinct stable-state
hypothesis: within some measured drug ranges, dose changes state proportions
more than state locations. It is a biological/modeling assumption to test.

The added classical model is
`p(y | d) = sum_k pi_k(d) Normal(y; mu_k, Sigma_k)` with shared means/covariances.
Observed doses have free proportions; EM responsibility counts and weighted
moments give closed M steps with the same variance floor. Unobserved-dose weights
are interpolated in log1p dose between adjacent observed weights. This forecasts
a denoised adjacent mixture and refuses extrapolation; it does not identify an
arbitrary missing-dose response without an interpolation assumption.

An explicit benchmark flag adds diagonal and full covariance versions for
K=1/2/3, two initializations and at most 100 iterations, retaining all original
nine methods. Initial means use standard k-means++ seeding and Lloyd refinement;
fit selection uses training likelihood only. Report every condition/method,
including failures. These tests are data-informed exploration, not independent
confirmation. A promising result still needs appropriate simple smoothing
baselines, same-family direct optimization, biological validation and external
replication. A model-family change is not evidence of EM-specific optimization
superiority or a new mixture algorithm.

## Nested State ST adaptation, frozen before task forecasts

This is a fine-tuned pipeline, not zero-shot use of released categorical labels.
Strictly load the original ST checkpoint before adaptation. Keep the complete
transformer and original condition encoder; prepend a learned projection from
the train-scaled degree-two log-dose basis to its original condition width.
Initialize one dataset batch embedding at the published batch-table mean.
Replace only the gene decoder's final linear layer with the explicit training
gene order, since the published 2,000-gene head has no verified matching order.
The released predictor requires native SE-600M 2,058-dimensional embeddings.
SE-100M 1,034-dimensional features are a separate readout question.

For each original drug and outer dose 1/10, reserve inner dose 5. Fit inner
variable genes/PCA on inner training only; refit the final representation on all
outer training rows. Query embeddings are never exported to predictor inputs.
Use paired training latent/RNA data for 200 decoder-MSE warmup steps (batch 128,
Adam learning rate 1e-3). Joint training uses the native latent-plus-gene energy
loss in FP32 distances, BF16 forward, Adam, clipping at 10, and four independent
256-cell sets averaged per optimizer step. Sample observed dose conditions
uniformly and control/target cells independently from training data.

Compare backbone learning rates 1e-4 and 3e-5; new task heads use a 10x multiplier.
At steps 100/300/1000, choose by inner-dose SW1, using three fixed-seed draws and
the same 64 projections. Resolve ties by smaller step budget, then learning rate.
Reinitialize from the released checkpoint and train on all outer training data
for the selected budget. The same architecture with random initialization is a
separate planned transfer control with the same adaptation and search rules.

Save all validation curves. Restore the final task checkpoint strictly and
verify a fixed prediction replay before producing outer predictions. The
trainer never reads outer target expression; a separate CPU evaluation uses the
original SW1/centered-SW1/mean-RMSE definitions. Short integration-smoke runs are
explicitly marked and refused by the comparison evaluator. This remains
data-informed pilot development, not independent confirmation or a claim that
the optimizer, statistical family or pretrained model has already won.

### Published chemical identity control (before formal outer FM evaluation)

The completed metadata audit 2858 contains three exact Dexamethasone conditions
(0.05, 0.5 and 5 uM) plus the generic DMSO_TF control. The target RNA dose units
remain unresolved. Add a Dex-only condition initialization control with features
`[1,t,t²,positive-dose-indicator]`: the initial first projection column is the
published control one-hot; the fourth is the mean of those three drug one-hots
minus that control; the two dose columns are zero. All columns are trainable.
Thus all positive target doses initially retain the published chemical identity
without guessing a physical dose conversion. This uses the native generic
control as a parameter prior; the target control cells retain the author's
EtOH vehicle identity. It does not assert equivalent vehicles.

Keep the default zero-initialized numeric baseline and apply the same frozen
learning rates, warmup, population set size, validation budgets and refit rules
to this control. Keep all curves and identify condition initialization in the
evaluation. This is a fairness improvement prompted by publisher metadata,
before reading any formal outer FM prediction scores; it is not independent
confirmation of a tuned hypothesis or an algorithmic contribution.

### Training-only trace calibration (exploratory fairness update)

After observing the first zero-condition pipeline's outer errors, independent
diagnosis 2866 found excess, rather than collapsed, variance: predicted/observed
PCA covariance trace ratios 1.92–2.29. This motivates a standard calibration
control, not a novel method or a preregistered confirmation.

For each observed training dose, use its training RNA and three model-predicted
populations. Compute each predicted draw's trace separately and average it.
Weight dose conditions equally and set
`s² = mean_d trace(C_observed_train,d) / mean_d,draw trace(C_predicted_train,d,draw)`.
Scale each query cloud around its own predicted mean, with no target RNA,
target covariance or test-score-based choice. Apply the same scalar to the
continuous RNA cloud; its mean is preserved, and report any negative values.
The PCA-space trace is calibrated; full RNA covariance is not claimed correct.

Keep two distinct controls: fixed post-processing of already selected source
forecasts, and full `training-trace` HPO. The latter estimates s only from inner
training populations at each existing validation checkpoint, selects the same
learning-rate/step grid on calibrated inner SW1, then refits and estimates s from
outer training only. Restore the original neural checkpoint and verify replay
before this saved scalar transform. Retain all source forecasts, scales, raw
costs and validation curves. A failed or degenerate calibration is not evidence
of a foundation-model accuracy failure. Independent data remain required.
