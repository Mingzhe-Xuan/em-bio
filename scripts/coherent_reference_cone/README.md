# Original-benchmark coherent reference tests

`run.py` validates exact frozen Kang/Baron parents before rebuilding their original
twenty queries. `run_native.py --dataset cellbench|gse220605` validates original
native caches, preserves all eight/six folds and calibration roles, and audits
actual complete reference groups. Both require Slurm and exact submitted source.
Pass the persistent `--storage-root`, unique `--run-id`, and `--expected-source`.
The biological runner also requires the same six parent inputs/statuses as
`../affine_reference_cone/run.py`. Default plan:
`configs/deconvolution-coherent-reference-cone-v1.json`.

Native tests use direct fitting; biological tests additionally compare type-only
EM on the same affine family. Shared simplex and typewise-permuted references are
matched controls. Failed qualifications and all three starts are retained, and
no partial qualified subset is promoted to an all-fold score. New settings are
optional and do not alter the original methods or benchmark definitions.

`diagnose.py` reads bounded prefixes of completed fit records from the three
original v1 producers under Slurm. It distinguishes rejected proposals, unmet
stationarity bounds, local rank failures and inner EM failures without using
truth or refitting. Prefix provenance and incompleteness are explicit; this is
not a complete benchmark score.
