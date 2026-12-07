# Fixed-benchmark RNA budget experiment

`run_budget_study` uses the original Kang sixteen and Baron four query pools.
Frozen programwise primary points first receive full-supported-gene physical
LP witnesses; the diagnostic never refits them or uses query labels. Independent
new budget fits retain all original profile/coherent/program controls.

`fitting.fit_program_case` accepts explicit partition, budget expansion and
same-family solver settings. Global likelihood convergence and physical type
readout uniqueness are separate gates. Tiny numerical rank is sufficient only;
failed rank triggers nonnegative budget-constrained readout LPs. Ambiguous
feasible predictions remain diagnostic and cannot become full benchmark scores.

`native.run_native_budget` retains original CellBench/GSE folds, RNA versus cell
targets and calibration labels. Geometry/case caching follows the old adapter.
No query truth determines partitions, intervals, expansion or stopping criteria.
All real arrays/fitting/witness analysis run exclusively through Slurm.

`diagnostics.summarize` separates global-gap failures, readout failures,
accepted full-support witnesses and post-fit source-budget transfer violations.
It preserves all denominators and changes no fitted parameter.
