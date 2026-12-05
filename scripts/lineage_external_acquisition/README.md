# Optional author-versioned external lineage acquisition

`run_acquire.py` obtains only the single author-public cHSPCTrack cells HDF5
listed in the unchanged [input source protocol](../../configs/lineage-inputs-v1.json).
The author [repository](https://github.com/tanaylab/cHSPCTrack) describes human
HSPC clones and public S3 data. The new
[acquisition settings](../../configs/lineage-external-acquisition-v1.json) do not
change the earlier LARRY task, fitted models, or default protocols.

The script requires Slurm, exact source, a verified private persistent workspace,
and a single dataset file lock. A direct compute-node HEAD must match the
author version's exact ETag, size and range support before transfer. Compute
nodes are not assumed to reach a login-loopback proxy. Curl uses If-Match,
bounded transient retries and direct HTTPS. Existing final files require their
recorded complete SHA. Resuming a prefix requires the exact asset identity,
saved prefix size/SHA, and an earlier response that passed the HTTP contract.
Unknown files and unverified prefixes are not overwritten or silently adopted.

`contract.py` validates the last HTTP response, exact version, whole/suffix byte
range, and byte-preserving transfer. Full size, SHA and readable AnnData
structure are checked before renaming a temporary download to the final file.
The multipart S3 ETag is **not** an author-published SHA-256. No published full
SHA is available in this protocol; this acquisition records the first observed
full SHA after authenticated, version-pinned HTTPS. It does not weaken or alter
the separate checksum-required `download_file` API.

The script probes HDF5 group keys, shapes, encodings, dtypes, and metadata column
names only. It never reads expression values or assumes that a layer named
`raw` is true UMI counts. Clone/timepoint completeness, expression units, and
FM compatibility require separate audits before modeling.

```bash
python scripts/lineage_external_acquisition/run_acquire.py \
  --storage-root /TASKROOT --run-id lineage_external_acquisition_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

Use the existing isolated lineage Python/h5py environment and CPU1/4GiB/30min
initially. The 2.64GB asset remains in the owned persistent dataset directory.
Small response/schema/hash receipts are stored under the run directory with a
completion manifest and returned by SFTP; the dataset is not put in Git or
parsed locally. All actual transfer/hash/HDF5 work runs in Slurm. Local tests use
tiny opaque prefixes, headers, and HDF5 metadata fixtures.
