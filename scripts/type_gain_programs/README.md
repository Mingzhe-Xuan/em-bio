# Frozen source type-gain feasibility

Both entry points require Slurm and the exact committed source before reading
data. The default protocol is `configs/deconvolution-type-gain-source-v1.json`.
No query deconvolution or calibration fit is performed in this phase.

`run.py` uses all original Kang/Baron source cases, the existing raw/baseline/
kang/baron/pancreas/profile/coherent/program parent inputs and statuses, plus
`--count-input` and `--count-status` for the original frozen count-program run.
`run_native.py --dataset cellbench|gse220605` uses the original native task
factory and its corresponding count parent. Both need `--storage-root`, a
unique `--run-id` and `--expected-source`.

Exact parent source, status, protocol and every artifact hash are checked.
Original full-source and A/B gene partitions are reused, never relearned on
validation counts. All original source cases/native geometries remain,
including unqualified old partitions and unavailable independent replicates.
CellBench RNA input mass is a shared technical condition; GSE repeat numbers
are explicitly unverified as shared drivers and do not create biological pairs.

Outputs include source likelihood parameters/histories, original program counts
and missingness masks, both validation weightings and all failure denominators.
They belong in ignored persistent result directories. A successful source fit
does not establish bulk accuracy, biological causality or algorithm novelty.
