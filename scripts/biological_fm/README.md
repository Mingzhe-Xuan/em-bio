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

`lora.py` accepts the same prepared input/status and `--native-root`, plus model,
storage, run and exact source arguments. The optional biological LoRA plan pins
the original native-proportion-adaptation-v2 budget and complete input/native
producer plans. Run `--diagnostic-only` first: both original datasets receive
their first ordered case, all37 candidates, inner-validation-only checkpoint
replay and zero query predictions. Full
adaptation requires `--integration-directory`, `--integration-job-id`,
`--integration-source` and `--integration-manifest-sha256`; native/cache/budget
and scientific source hashes must match. Outputs are separate persistent
`biological-fm-native-lora-diagnostics` and `biological-fm-native-lora` runs.
Query scoring remains a separate read-only job. No score is supplied by a
diagnostic alone.

`pseudo.py` runs either original Geneformer family on all20 cases, using the
same prepared input/native roots and exact source/run/storage arguments. Its
optional plan pins the original pseudomixture-readout-v1 budgets and native
producer plans. Both phases generate1024 rows; every original feature view
uses all2-width/3-checkpoint head candidates. Whole-donor inner validation and
zero extra mixture labels remain explicit. The persistent output category is
`biological-fm-native-pseudo`; native loading/replay and every saved head must
pass before separate read-only scoring can adopt the result.

`score_adapted.py` waits for a committed exact producer plan for all four fully
completed adaptations. Supply that plan, the common persistent `--runs-root`,
the unchanged original3688 input/status, storage, run and exact source. All
four complete20-case producers must pass full SHA, budget, parent and per-case
replay gates before truth loading. It performs no fitting or reselection and
retains every fixed/native-selected readout in a separate persistent
`biological-fm-native-adapted-evaluation` run.

The separate original316 control uses `frozen.py --extra-model-profile
original316-v1 --plan configs/deconvolution-biological-native-original316-v1.json
--model geneformer-original316 --model-directory ROOT/models/geneformer-v2-316m-external-v1`
with the same input/status/storage/run/source arguments. The explicit directory
must be a regular owned task model directory. All20 original cases, native
1152-wide views, zero real mixture labels and original kernel grid are required.
Default four-model behavior and manifests are unchanged. Queue this one-GPU
work after the existing formal efficiency allocation; resource acquisition
does not authorize skipping full publisher SHA or independent loader replay.

Use `score_frozen.py --extra-model-profile original316-v1` with a separate
one-model producer plan after full successful fitting. It requires the exact
new fitting protocol and the same original3688 evaluation source, all20 cases
and complete artifact/status hashes. This optional scorer does not claim that
one producer completes four models, and does not modify the default scorer.
Real316M scores and its complete efficiency measurements remain required
before treating that baseline as completed comparison evidence.
