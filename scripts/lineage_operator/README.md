# Optional operator experiment

`run_finite.py` runs a frozen synthetic protocol under Slurm only. `simulation.py`
generates linear two-state birth/death/switching trajectories using direct
Gillespie events. Early removed cells and remaining cells are disjoint. Observation
thinning follows physical harvest; late cells are descendants of the remaining
cells. A resource-bound failure raises rather than silently truncating trajectories.

Input: [frozen optional plan](../../configs/lineage-operator-finite-v1.json), persistent
task storage and exact source commit. Output: config/source/dependency receipts,
every method attempt including rank/log failures, group summaries with explicit
valid/attempted denominators, simulator timings, and all generated count arrays
as server-side NPZ files, followed by complete SHA-256/size inventory.

Launch with the existing `scripts/slurm_cpu.sh`, using the isolated `.venv-lineage`
interpreter via the documented `os.execv` launcher. Pass `--storage-root`, `--run-id`
and `--expected-source`; no login-node batch or local real-array processing is
allowed. This unit does not change that Slurm wrapper or an existing environment.

The four methods separately vary same-cell correction and union/intersection
selection, without changing previous EM or lineage-moment defaults. Scalar,
type-biased, drifting, clone-shared and early-single-founder cases remain visible.
Ordinary regression is an information-matched basic control, not a substitute for
a full CoSpar/CLADES or neural baseline reproduction.

An independent follow-up, `run_invariant_finite.py`, uses `simulate_mixed.py` and
`configs/lineage-operator-invariant-v1.json`. It preserves the original pure-clone
generator and entry point. Mixed initial states test whether correcting same-cell
pairs is needed for the row/column-scaling invariant; for pure initial clones the
ordinary and corrected invariant can coincide. It records both original spectral
and optional association/bound readouts and every failure. The optional equal-log-
diagonal point readout is a known synthetic-generator property, not an assumption
established for real cells; a plug-in population bound is not a confidence bound.
