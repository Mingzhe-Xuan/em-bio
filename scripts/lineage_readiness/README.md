# Independent real-lineage readiness audit

`run_audit.py` reads the already acquired LARRY clone MTX and metadata under Slurm.
`audit.py` returns global clone-size inclusion, every library's prefix/population/
time/well inventory, cross-partition clone overlap, missing/ambiguous labels, and
factorial-Gram ranks on the full released author-state basis. RNA X is never read.

Input: [explicit readiness plan](../../configs/lineage-readiness-v1.json) plus the
unchanged [original input protocol](../../configs/lineage-inputs-v1.json).
Exact prior input sizes/full hashes must match. Output: JSON inventory, source
hashes, config/source/output receipts in an exclusive persistent task run.

No released clone is filtered by size, time intersection or state. Library-prefix
partitions and possible serial Well paths are hypotheses, not verified independent
experiments. An active early-state subspace rank is only a diagnostic; excluding
new late states does not establish closed dynamics. Missing annotations on clone-
labeled cells or multiple clone assignments block conditional state-pair diagnostics
for the affected group. Unlabeled cells have zero clone-pair contribution and need
no state imputation; their missing annotations remain in the inventory.
All groups and defects remain in the inventory. There is no dynamic rate fit,
causal validation, or inference that unreleased singleton barcodes were complete.

This module leaves the original `scripts/lineage_inputs` audit unchanged.
