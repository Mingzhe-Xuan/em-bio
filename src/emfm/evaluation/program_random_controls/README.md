# Additional size-matched random partitions

This optional module tests whether the original count-program gain is stable
against five additional random partitions of the same program sizes. It keeps
the original five-M grid and all four benchmarks:75 controllers produce100
dataset/M/seed settings. The original random partition remains a separate
anchor, and the learned estimator and main M4 are never selected again.

Only `count_random_seed_override` changes. Source count EM, its starts/priors,
reference, panel, queries, raw initialization, bulk estimator and calibration
retain their original settings. With no override the old seed and partition
are bit-identical. Random seeds do not add biological donors; M1 is a trivial
single-program control even when its seed name differs.

`plan.py` checks exact original40-point reference coverage and every learned
metric against its original value, including original ineligible CellBench
M8/M16 points. An anchor also replays the original random score. Complete failed
query/fold denominators remain mandatory; missing scores are never replaced by
successful-only values or another solver.

All real fits, score collection and plots require Slurm. The coordinator uses
the unchanged original biological/native runners and writes independent child
and controller directories, preserving all old results. Collection requires
exactly75 unique producers and100 point identities. Seed ranges are descriptive
algorithmic variation, not population confidence intervals or p-values.
