# Raw-pair replay of the same observations

`run_replay.py` is Slurm-only. It validates the immutable temporal input completion,
source, protocol, every original artifact hash, all 50 datasets and 150 prior method
rows. `data.py` loads only `observed_0/1/2` from each NPZ; hidden actual/removed
counts, rates and captures cannot enter the fitting API. Calculated G/H must match
the prior corrected-union tables exactly. No data are regenerated or selected.

The [frozen replay plan](../../configs/lineage-raw-pair-replay-v1.json) adds joint
GEM/direct, fixed-Gram GEM and ordered-Gram GEM, with identical explicit starts and
bounds for the same-objective joint comparison. Truth and model-validity flags are
used after fitting solely for scoring. One-way/time-varying controls and every
failure are retained; numerical success is not model certification.

Input arguments: `--input-run`, `--storage-root`, exclusive `--run-id` and exact
`--expected-source`. Use the unchanged CPU Slurm wrapper/isolated interpreter;
no login-node or local replay. Output includes 200 compact attempts, 50 full fixed-
start/iteration trace files, the byte-identical 150-row/600-readout prior baseline
file, input/config/source/dependency receipts, summary and complete size/SHA inventory.
All artifacts remain generated files outside Git. Point-error summaries include
valid/attempted denominators; paired optimization comparisons use identical data.

See [working model](../../src/emfm/models/lineage_raw_pairs/README.md). This study
does not establish a true branching likelihood, calibrated uncertainty, physical
individual rates, solver superiority, method novelty, or biological accuracy.
