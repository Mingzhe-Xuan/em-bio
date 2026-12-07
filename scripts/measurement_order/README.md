# Original measurement-order diagnostic

Run `run.py --storage-root PATH --run-id UNIQUE --expected-source COMMIT`
inside `scripts/slurm_cpu.sh`, using the existing numerical virtual environment.
The default plan is `configs/deconvolution-measurement-order-v1.json`.

Slurm and exact source guards execute before reading real data. The original
CellBench protocol is compared to its committed parent and the existing task
factory verifies every original cache artifact. Outputs use a new persistent
directory and include all eight folds, source/calibration IDs, failed trials,
validation scores and an artifact manifest. No original configuration changes.
No new query fit, target, gene set, sample or calibration label is introduced.

The separate run_query.py --dataset cellbench|gse220605 uses the query protocol
configs/deconvolution-measurement-order-query-v1.json and the same storage,
run-ID and source flags. It requires all original 8/6 folds and preserves their
source, complete calibration and evaluation roles. A successful run must replay
the original pooled-count RMSE and retains every failed model/fold. Outputs
include compressed query traces and a producer scalar summary.

The zero-refit diagnose.py accepts a complete query --input, --status and
--expected-parent-source, plus the usual current source/storage/run-ID flags.
It verifies every parent artifact before parsing actual traces inside Slurm.
Its scalar summary distinguishes failed calibration, skipped queries and
first-order numerical failure, retaining all original row/fold denominators.
