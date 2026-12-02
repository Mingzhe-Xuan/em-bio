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
