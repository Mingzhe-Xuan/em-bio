# Independent biological application evaluation

`design.py` validates literal subject joins, computes complete-case phenotype
audits and assigns deterministic nested sample-size subsets independently of
outcomes. It accepts metadata/IDs and returns identities and audit records.
These utilities do not modify GPGA, define a new benchmark or tune a model.

Application fitting and biological evaluation will consume verified audits,
reference-only feature panels and independent clinical/flow measurements.
All donor-level observations and failed settings must be retained.
