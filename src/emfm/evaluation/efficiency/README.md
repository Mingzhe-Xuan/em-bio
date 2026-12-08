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
