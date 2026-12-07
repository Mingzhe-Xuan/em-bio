# Source unit adapters

`biological_evidence(case, plan, side=None|'A'|'B')` extracts the original
source cells and reconstructs exactly the existing split's deterministic local
indices. The entire query donor is already absent. IDs denote original rows
within the disjoint donor/type inputs, not newly simulated units.

`native_evidence(task, units, plan, split_audit=..., side=...)` uses actual pure
reference library IDs and, for validation, only the frozen training side.
Calibration/evaluation rows are rejected. GSE fractional counts remain explicit.

The optional `source_evidence_policy=independent_unit_variance_v1` enables these
adapters; absence returns no weights and preserves all old defaults. Full-source
and A/B weights are learned separately, never from a validation side or query.
Availability and all gene/type weights are persisted with program audits.
No new benchmark, target, gene panel or calibration budget is introduced.

`diagnostics.summarize` classifies frozen source-fit and bulk failures while
retaining every source geometry/case, validation direction and bulk attempt.
It copies only already produced weight-availability/minimum/median scalars,
not raw weight vectors, and never refits or chooses query methods.
