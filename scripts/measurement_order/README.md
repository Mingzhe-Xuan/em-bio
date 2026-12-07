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
