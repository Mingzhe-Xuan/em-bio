# Efficiency measurements

`telemetry.StageRecorder` measures explicit stages with an optional CUDA adapter.
It synchronizes before/after wall timing and resets allocator peaks per stage.
GPU peaks are absolute allocated/reserved bytes, not extra bytes above baseline.
The optional Linux sampler sums resident bytes over the current process tree at
a recorded interval. Shared pages can be counted more than once; brief peaks
between samples can be missed. This is sampled tree RSS, not unique memory/PSS.

`telemetry.measure_process` starts a fresh argument-vector process, includes
startup/imports in wall time, samples that child's process tree, and retains
nonzero exit/timeout status. A timeout kills only its new owned process group.
It cannot turn a failed/partial process into a valid timing observation.

These utilities do not change the estimator or use query truth. Method-specific
workers must preserve all original adaptation/selection budgets, recompute warm
answers, and verify prediction/eligibility replay before timing acceptance.
Cold startup, source fitting, calibration and query costs must remain separate.
The [protocol](../../../../docs/research/deconvolution-completion-evidence-v1.md)
defines the full comparison. Instrumentation alone is not a completed benchmark.

`primary.py` fits the original full biological reference/count programs, and
charges the mandatory raw initialization and M4 solver for every query. Warm
queries retain the fitted source programs, but always rerun both query solvers.
`native.py` retains all fixed native feature views and the original source-only
head grid, 37-checkpoint State LoRA or 1024-pseudomixture-per-phase Geneformer
budgets. Fresh warm count-to-native-feature extraction is included; no encoded
query answers are cached. Source fitting and the first query are integrated in
the original head APIs and are named together instead of claiming an isolated
first-query latency. Native loader/encoding integrity replays are explicitly
charged and marked in their own stages. Full-producer validation belongs in the
outer controller, outside measured workers. Measurements require original
prediction, eligibility and selection replay before acceptance.

`stochastic.py` provides an explicit BLADE-only source/default-budget/identity/
qualification/RNA-transfer validator for its original parallel random starts.
It preserves original conditional RNA outputs and compares them to the pinned
source-mass audit. It never claims numeric replay or modifies the author RNG.
Strict replay remains the default for every pipeline. `diagnostics.py` requires
complete, nonoverlapping prior warm-diagnostic method/query coverage before
formal repetitions; original unqualified results remain censored. The optional
contract and all prior strict failures are described in the measurement protocol.

`environment.worker_temp_path` reserves socket-name space in a short, unique
local `/tmp` root. Actual torch CPU-tensor IPC is checked by the Slurm software
probe before native profiling. Persistent output/checkpoint paths are unchanged;
the earlier AF_UNIX failure is infrastructure evidence, not method runtime.

`state_query.py` optionally replays original full-fold tokenization RNG context
while skipping GPU encoding for source-only batches. New tokens/weights/masks
are checked against cold inputs solely for integrity, then forwarded fresh.
Frozen queries retain their original batch; adapted queries use the original
native-token fraction readout. CPU tokenization/identity checks and synchronized
query-forward/head costs are separately recorded inside total warm cost.
This opt-in profiling adapter does not replace independent-query mode or alter
the frozen/LoRA estimator, precision, source roles or original error tolerance.

`reporting.py` verifies the entire randomized formal design before producing
complete-group timing tables. It suppresses every summary for a method/workload
with any invalid repetition. Same-query accuracy is scored only after fitting,
using the training-selected native readout; it is not the full benchmark macro
RMSE. Technical timing ranges are not population confidence intervals. Fixed
native views share one pipeline cost and BLADE's explicit stochastic contract
is labeled separately. The read-only Slurm collector audits all producer files
and never runs new estimator fits.

`terminal.py` resolves checksums for a predeclared terminal formal job. The
dependent Slurm entry point can therefore be scheduled while measurements are
still running, without weakening the collector's full artifact audit or
mistaking a queued job for an observed result.

`additional.py` checks complete original fold coverage, immutable input/source
identity and failed-fold null macro scores before later-ready statistical
baselines can enter the same efficiency protocol. Preparation and measurement
are separate producers; neither preparation nor passing unit tests is a timing
result.

`state_lora.py` provides a separate opt-in original-refit contract, authorized
only by the two pinned model-specific original-flow probes. It verifies exact
scientific source, native inputs/features, source roles, initial adapters,
all37 candidates and six ridges, native weights, and saved-checkpoint replay.
Selection must still minimize the same source-only validation score over the
complete grid; its winner may change between numerically variable refits.
Every resident query is recomputed and strictly compared with its own fitted
checkpoint. Original-fit prediction distances and selection changes are saved;
neither exact independent-training replay nor population uncertainty is claimed.

`original316.py` validates the separate optional original316M frozen pipeline.
The `original316-v1` profile requires the pinned complete20-case native producer,
all five native feature spaces and exact native/checkpoint replay. Its owned
model directory and extension protocol hash must match the prior warm diagnostic.
The original twenty pipelines, default encoder arguments, fitting grids,
resource allocation and replay tolerance are unchanged. The extension fits the
same original two first biological folds, then measures five fresh cold fits
and five fresh resident queries; neither code tests nor an encoding loop is a
timing result.
The read-only complete-design summary also reports
`warm_serial_queries_per_second`: five accepted warm queries divided by the
sum of their charged inference, raw-initialization and calibration stages.
This is a serial rate for the declared workload, excluding warmup and logging;
it is neither the inverse of the median latency nor a saturated batched server
throughput. An incomplete group has no rate, and a zero total time cannot
produce an infinite rate. Original measurements and latency definitions stay
unchanged. Cost/accuracy point identifiers use fixed-order text placement and
leader lines; measured coordinates are never jittered or relocated.
