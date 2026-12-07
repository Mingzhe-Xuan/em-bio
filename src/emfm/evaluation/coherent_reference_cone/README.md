# Shared physical reference contrasts

Inputs retain the original genes, references, query counts and targets. `inputs.py`
uses only actual groups present in every type for aligned contrasts while retaining
all source libraries in the original pooled baseline. No missing group is imputed.
With no complete groups the contrast is zero and the baseline remains fixed.

`fitting.py` supplies three deterministic positive starts without query truth.
`study.py` runs the original twenty Kang/Baron queries with frozen old controls,
an independent affine relaxation, aligned and typewise-permuted simplex/affine
models, and a same-family type-only EM comparison. All attempts and costs remain.
`native.py` applies the same optional models to all original eight CellBench and
six GSE220605 folds and the original calibration budgets. No new benchmark.

Joint coherent fits are nonconvex; block stationarity and a local type-rank check
are required and are not a global optimality or global identification claim.

`diagnostic.py` summarizes scalar fit statuses and failure evidence from bounded
prefixes; it never uses query truth or promotes the prefix to a full score.

`feasible_source_starts=True` optionally contracts an infeasible reference-weight
initialization toward the all-source baseline, using only source profiles. The
line fraction is recorded; the final statistical family and gates are unchanged.
Absent this option the original v1 initializer remains available as an ablation.
