# Optional external metadata audit

This entry point inspects the author human HSPC file without requiring a complete
target copy. It leaves the existing acquisition, SFTP finalizer and metadata
audit unchanged. It requires a complete-source opaque part-hash manifest,
explicit manifest SHA, exact Git source, and Slurm. An actual in-job network
probe must first establish that the configured loopback SOCKS path is usable.

```
python scripts/lineage_remote_metadata/run_audit.py --manifest MANIFEST.json \
  --manifest-sha256 MANIFEST_SHA --storage-root OWNED_TASK_ROOT \
  --run-id UNIQUE_ID --expected-source GIT_COMMIT
```

Outputs: source/config record, HDF5 structural schema, the five author obs
columns as gzip CSV, descriptive groups, early-selected clone pair coverage,
verified-part receipt and full artifact hashes. The reader does not access
expression values. Future observed zeros mean undetected at the later sampling,
not established biological extinction. The dataset contains observed clones;
neither all seeded wells nor all physical capture rates are thereby known.

The range cache is exclusively locked. Exact part hashes reject changed author
bytes and corrupted cache. Zero network retries and an explicit 256 MiB new-byte
budget preserve failures without starting an uncontrolled transfer. Previously
validated parts can be reused by a separately authorized continuation. No
complete target adoption or author-published full checksum is claimed.

The original plan retains the full structural audit. Passing
`--plan configs/lineage-remote-required-metadata-v1.json` selects a separate
`required_obs_only` scope: it directly inspects only the five requested author
fields and does not enumerate all obs columns or inspect RNA containers. This
reduces unrelated range I/O. RNA structure, gene identity and raw-count units
remain explicitly unverified in that scope; it cannot certify an FM input.

The independent `configs/lineage-raw-assignment-audit-v1.json` adds only
`clone_id` and `well_id` through the optional `additional_obs_columns` setting.
This supports checking composite identifiers against original nullable fields.
It does not reinterpret or remove any rows. The original five-field plans keep
their exact requested fields and defaults.
