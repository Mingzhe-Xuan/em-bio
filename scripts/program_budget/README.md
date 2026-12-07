# Fixed-benchmark program RNA budgets

Submit `run.py` (original Kang/Baron cases) or `run_native.py --dataset
cellbench|gse220605` using `scripts/slurm_cpu.sh`, an exact committed source and
`configs/deconvolution-program-budget-v1.json`. The biological CLI requires the
same frozen raw/baseline/kang/baron/pancreas/profile/coherent/program inputs and
statuses as the previous physical-readout replay. All parent source/status,
protocol and full artifact hashes are checked before any fit.

The primary uses four type-response groups and empirical source budget ranges.
Expansion .10/.25, unlimited ranges, size-matched random groups and same-family
EM are independent controls, never chosen from query accuracy. Native folds
retain their original external calibration labels and RNA/cell target.
Generated artifacts go to owned persistent task directories, never ordinary Git.

Original programwise points receive a zero-refit full-support LP witness audit.
Full benchmark scores require both likelihood convergence and a physical type
readout certificate. Failures and their diagnostic predictions are retained.

`diagnose.py` consumes the complete, hash-pinned biological parent through
Slurm and emits small scalar mechanism summaries without refitting or selection.
