# Lineage catalog integrity

`audit_catalog(metadata, columns, missing_labels, candidate_patterns)` returns
descriptive JSON for a five-field author metadata table. It reports clone size
tails, global singletons, identifiers shared across experiments/conditions,
candidate sentinel patterns, early-only count capacity and state labels.

Candidate patterns are hypotheses about identifier semantics. Matching rows
are counted and retained; they are never silently dropped or declared missing.
The explicit author missing-label list is used only for descriptive assignment
counts. No model is fitted and no RNA values are read. Real table processing
must run on Slurm. Tiny fixtures can test these contracts locally.

`audit_raw_assignment` separately compares a composite `nan_` prefix to the
underlying nullable `clone_id` and `well_id`. It reports agreement and all
disagreements without filtering. A nonmissing composite string alone does not
establish a measured clonal assignment. The optional raw export plan is
`configs/lineage-raw-assignment-audit-v1.json`.
