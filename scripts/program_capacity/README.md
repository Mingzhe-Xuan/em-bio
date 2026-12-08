# Fixed program-count runs

Use `run.py --dataset kang-baron|cellbench|gse220605 --program-count M
--storage-root ROOT --run-id UNIQUE --expected-source COMMIT` through Slurm.
The immutable source snapshot launcher must use a Python with the existing count
runner's NumPy/SciPy/pandas dependencies. No new scientific package is required.
M is one of 1,2,4,8,16 from `configs/deconvolution-program-capacity-v1.json`.

Kang/Baron additionally requires the same `--raw-input/--raw-status` and parent
pairs `baseline, kang, baron, pancreas, profile, coherent, program` used by the
original count runner. Native datasets use their original frozen caches and
source groups. Every original verification remains active.

One point writes an exclusive controller under
`runs/deconvolution-program-capacity-controller/UNIQUE` and the delegated arrays,
traces, predictions, source validation and full manifest under
`runs/deconvolution-program-capacity[-native]/UNIQUE`. Exact M-labelled learned
and size-matched random methods replace only the new-method entries in a derived
runtime plan; original source files and default configurations remain intact.

Completed means the full attempt was retained. At M other than 4 it may include
failed source groups, nonidentified fits and null RMSE; these must remain visible.
At M4, missing qualification or drift beyond 1e-7 rejects the run for adoption.
This entry point executes one point, not an automated search or a claim that all
appendix experiments have been completed.
