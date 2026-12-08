# Original native biological FM controls

`encoding.py` uses the same four pinned publisher checkpoints, native tokenizers,
and complete feature views as the original technical task controls. It accepts
the original biological gene IDs/counts and donor/type pools; no target labels
enter the encoder. Identical gene IDs are merged with exact count conservation.
Model vocabulary coverage and native count formats are recorded per case.

Geneformer retains all last/penultimate mean views and, for cancer104M, both CLS
views; their fixed concatenation follows the original sorted view order. The
original pseudo-count encoder is reused only as a label-free count encoder;
actual biological rows receive an additional independent author-loader replay
on the exact first tokens, using the original 1e-4 tolerance. No pseudo labels
are introduced by encoding.

State retains cell, dataset and full views. Every captured native token row is
replayed against unmodified native inference before adoption, with the original
1e-4 tolerance. Captured IDs, weights, masks and protein table identity are saved
for the original optional LoRA control; this encoding stage does not train it.
All actual model loading/encoding runs through one allocated Slurm GPU.

`readouts.py` applies the original kernel/ridge grid to whole-donor inner
validation and all permitted final source pools. `evaluation.py` only scores
already saved predictions, checks exact original query IDs and all20 cases,
and reports per-case MSE and the same original dataset macro RMSE. Actual
evaluation is a separate Slurm job after full producer/status/SHA acceptance;
it cannot fit a head, change a selection or calculate a successful-subset mean.

The publisher-default State sampler remains the default. Failed original
biological runs3905/3906 are retained: fully positive narrow measured panels
cannot fill its requested zero-gene slots, and negative auxiliary decoder
sampling also requires nonexistent zero genes. `state_panel.py` is an explicit
`measured-panel-v1` input compatibility adapter. It uses the same measured
gene/protein axis, native raw/log branch, expression ranking, CLS convention
and 100*log-expression weights; sentence length is min(publisher limit,G+1).
It adds no unmeasured zero genes. Unused decoder-loss task sampling is omitted;
the pinned encoder forward uses sentence IDs/masks/weights, then independently
looks up auxiliary X only after returning cell/dataset representations.
Native model weights/inference and all head grids remain unchanged. Whole-case
native inference/captured-token replay is still required. This input adapter
must be disclosed alongside biological State results; it is not a change to
the original completed technical-task baselines.

`lora.py` is the original finite-budget State LoRAv2 control on the same
biological roles. It retains the six ridge strengths, rank8, all3x3 learning
rate paths, checkpoints1/5/25/100 and zero-step, raw-score MSE and final simplex
prediction. Every candidate/final refit resets the original adapters and head;
all frozen native parameters must remain unchanged. Captured-token replay
precedes selection and saved adaptation weights replay at1e-5. Query targets
remain NaN. The first original case per dataset is a separate diagnostic with
no final refit or query prediction, but a selected inner-training checkpoint is
saved and replayed only on validation rows; a matching successful diagnostic is required
before all20 cases. This input adapter does not modify original technical runs.

`pseudo.py` retains the original Geneformer1024-sample synthesis and all MLP
head/view candidates. Inner synthesis uses only inner-training pure pools;
final synthesis regenerates from all permitted source pools. Each generated
batch requires independent native author-loader replay before head fitting.
Recipes, generated-count hashes, native audits, feature caches, all fixed-view
heads and query predictions are saved; selected heads replay at1e-6. Generating
shares and original biological targets are panel RNA/read shares, with identity
conversion and no additional real mixture or cell-fraction labels. Actual
validation remains source-only pure donor labels. Synthesis is technical
reference sampling, not independent biology or experimental mixtures.

`adapted_evaluation.py` accepts complete20-case adapted producers only, with
exact source/status/artifact hashes, original budgets and prepared/native
parents. Diagnostics and frozen readouts cannot substitute for adaptation.
Every case must retain all37 LoRA checkpoints or1024 pseudo rows and all native
view/head candidates, plus saved checkpoint replay. Query truth is only read
by a separate scorer after all four producers pass these checks.

The independent optional `original316-v1` profile adds the already pinned
Geneformer-V2-316M checkpoint without changing `MODELS`, the default four-model
plan, or their prior results. `resolve_model_spec` requires that explicit profile
and the absolute task-owned `geneformer-v2-316m-external-v1` directory. Its native
18-layer model has1152-wide last/penultimate mean and CLS views and their fixed
4608-wide sorted concatenation. The shared count encoder binds version/width to
the strict publisher variant rather than assuming that every V2 model is768-wide.
All publisher tensor, native tokenizer, independent author-loader and saved-head
replay checks still apply. This frozen control uses the same20 source-only
biological roles and kernel grid; it is not author classification fine-tuning.
