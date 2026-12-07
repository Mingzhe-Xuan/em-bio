# Reference cone runners

`run.py --help` accepts the six pinned original Kang/Baron input/status pairs and persistent storage arguments. `run_native.py --dataset cellbench|gse220605 --storage-root ... --run-id ... --expected-source ...` uses the original validated source caches and their original 8/6 folds; no new assets are downloaded. Both actual runners require Slurm and exact submitted source.

See [protocol](../../docs/research/deconvolution-affine-reference-cone-v1.md). The biological runner preserves the original reference tensor. The native runner decomposes the same permitted pure libraries into existing RNA-input groups (CellBench) or repeat indices (GSE). It divides the original total pseudocount across groups so the old pooled reference is exactly nested. This changes the estimator, not the data or label budget. All native gain calibration and fold weighting remain original.

Flat generated artifacts use the owned persistent store and are adopted through bounded SFTP/full SHA. Native large gene arrays are stored once per source geometry; contributions are losslessly represented by saved bases and fitted coordinates, and sparse LP dual multipliers preserve every nonzero value. No real matrices are parsed or fitted locally.

Unequal actual group counts across types are supported without dropping source libraries. Exact duplicate padding is numerical only, with zero pooled weight and no added profile span. Geometry/audit and completed fold/calibration checkpoints persist if a later fold fails. Failed run prefixes, statuses and receipts remain distinct from successful complete runs.

`diagnose_native.py --plan configs/deconvolution-affine-numerical-diagnostic-v1.json --storage-root ... --run-id ... --expected-source ...` reads only the frozen, SHA-locked numerical traces under Slurm. It reports failed cone optimality/identification evidence without fitting, scoring target errors, or changing convergence thresholds.

`recertify_native.py --dataset cellbench|gse220605 --plan configs/deconvolution-affine-recertification-v1.json --storage-root ... --run-id ... --expected-source ...` validates complete frozen parent artifacts and replays unchanged points with the separately proved sharp norm bound. It makes no new fits, preserves the `1e-6` threshold and original calibration roles, and checks all previously available predictions for equality.
