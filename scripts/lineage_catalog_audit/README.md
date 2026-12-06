# Catalog audit

Run `run_audit.py --inputs ADOPTED_METADATA_RUN --storage-root OWNED_TASK_ROOT
--run-id UNIQUE_RUN --expected-source EXACT_COMMIT` through Slurm. The default
plan pins the successful required-field audit's complete manifest and exported
metadata hash. This audit never opens the original HDF5 or uses the network.

Outputs are config, descriptive catalog audit, completion and artifact hashes.
No rows are filtered and no candidate sentinel is silently reinterpreted.
Identifier patterns and example budgets are optional explicit settings in the
separate `configs/lineage-catalog-audit-v1.json`; original protocols are unchanged.
