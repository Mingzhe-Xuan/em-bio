# Original biological FM baseline inputs

Run `prepare.py` through the immutable Slurm snapshot launcher. Supply the
original3688 input directory, its durable `--input-status`, `--input-source` and
`--input-manifest-sha256`, plus `--storage-root`, `--run-id` and the exact
`--expected-source`. The optional frozen plan pins the complete original input
producer, all16 Kang and4 Baron cases and zero real mixed training labels.

The output category is `deconvolution-biological-fm-inputs`: each original case
has sparse source donor/type pools plus its unchanged query, typed native
adaptation roles with NaN query labels, and the original source-row pooling
audit. The complete manifest covers all20 cases. Original evaluation files are
not deserialized or copied into the fitting cache. All real preparation is
Slurm-only; this stage does not encode any model or supply a score for5.1.

Downstream frozen regression, State LoRA and Geneformer synthetic-head stages
must retain their native representations, model assets and original candidate
budgets, state explicitly that inner validation contains pure source pools,
and load original query scoring truth only after fitting and prediction. The
completed technical-task pipelines and the separate weaker frozen NNLS controls
are not replaced by this adapter.

Run `frozen.py` through the immutable snapshot launcher with one allocated GPU,
the successful prepared `--input` and `--input-status`, `--storage-root`,
`--model`, `--run-id` and `--expected-source`. The optional plan pins the actual
20-case producer and original kernel grid. All native views, selections,
checkpoints, query predictions and State tokens are persisted, with full SHA
and native/checkpoint replay. It never opens an original evaluation file.
The output category is `biological-fm-native-frozen`. Frozen results do not
complete the separate original LoRA/pseudomixture MLP baselines.

State's optional `--state-panel-policy measured-panel-v1` repairs the native
narrow-panel inference boundary without adding unmeasured genes. The default
publisher sampler remains available; failed default runs and their partial
outputs are retained. Use new run IDs and rerun all20 cases, disclose the input
policy and retain the same native/captured-token and checkpoint replay gates.

`score_frozen.py` is a separate read-only Slurm evaluator. Supply the committed
four-model producer plan, exact runs root and original3688 input/status, plus
storage/run/source arguments. It requires all four successful complete20-case
producers, native/checkpoint replay and all artifact hashes before original
evaluation truth can be loaded. Every original native readout remains visible.
