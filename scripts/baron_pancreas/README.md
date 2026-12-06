# Official pancreas input audit

Download the official source URL from the frozen plan into the owned task
`datasets/baron-pancreas-v1` area, using an independent temporary filename and a
receipt of successful HTTP completion, URL and actual file size. Heavy archive
fingerprinting, validation and conversion run through Slurm in `audit.py`.
Receipt inputs and archive must be nonsymlink paths inside that owned area.

`audit.py` requires archive, download receipt, persistent storage root, fresh
run ID and submitted source. It hashes the archive before and after parsing,
validates all four human CSV/CRC streams, then saves counts, metadata, genes,
audit, config and complete output hashes. First acquisition records an observed
source SHA, not an independently published expected checksum. Future benchmark
consumers must pin the adopted source and audit producer manifests/status.

Output category is `deconvolution-baron-audit`. Audit success and actual benchmark
readiness are reported separately. No model fit or gene selection happens here.
