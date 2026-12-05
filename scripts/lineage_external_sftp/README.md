# Optional SFTP resource fallback and Slurm adoption

This separate [protocol](../../configs/lineage-external-sftp-v1.json) preserves
the original direct compute-node downloader. Run 3509's direct S3 HEAD timed out
before transfer, so the authorized large-file SFTP fallback can be used.

Acquire opaque author bytes locally using the fixed source URL, If-Match ETag,
and exact size; record their full SHA solely for source/destination transfer
integrity. Do not parse the dataset locally. Upload binary bytes with resumable
SFTP to `stage.staging_name(source_sha)` inside the owned task dataset directory.
Only after all bytes are acknowledged, write the small exact staging receipt.
No temporary upload becomes a formal dataset before Slurm validation.

`stage.py` checks the complete full source SHA, exact source asset/version/size,
SFTP mode, acknowledged bytes, and SHA-derived temporary basename.
`run_finalize.py` requires Slurm, exact source, private owned paths, and the
receipt. It checks the **entire target SHA** against the source SHA, probes
HDF5 structural metadata without reading expression values, then atomically
renames the temporary file. It never overwrites an existing final dataset and
does not modify the original downloader or its operational failure records.

```bash
python scripts/lineage_external_sftp/run_finalize.py \
  --staging-receipt /TASKROOT/datasets/lineage-inputs/chspctrack/STAGE_RECEIPT.json \
  --expected-asset-sha256 FULL_SOURCE_SHA256 \
  --storage-root /TASKROOT --run-id lineage_external_sftp_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

Use the unchanged isolated lineage Python/h5py environment, CPU1/4GiB/five
minutes initially. Only small receipt/schema/hash outputs return through SFTP;
the 2.64GB dataset remains server-side. This validates transfer integrity and
readable structure, not RNA units, clone/time completeness, or model accuracy.
The source SHA is the first observed author-resource digest, not a checksum
published by the authors. Every real target hash and HDF5 check runs in Slurm.
