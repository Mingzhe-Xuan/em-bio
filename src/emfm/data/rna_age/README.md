# RNA-age source and schema audit

This independent module stages three frozen GEO assets and audits their count
channels. It does not change older downloaders, model defaults, or references.

`assets` freezes HTTPS identities and published byte sizes. `staging` obtains at
most 8 MiB per request, checks exact HTTP ranges, and refuses changed validators.
Each request allows 60 seconds for at most 8 MiB; a measured 1 MiB transfer took
about 7 seconds on the initial link. Failed requests report curl diagnostics and
are not recorded as complete. Resumable chunks are not a scientific integrity
certificate. `source`
performs whole-source SHA-256, complete gzip CRC/decompression, and freezes the
first-seen digest under Slurm. These sources have no independently published
SHA-256 in the inspected metadata: the record is explicitly trust on first use.

`h5ad.audit_h5ad(path, relations, max_nnz)` reads only axes, annotations, X and
layers. It reports count statistics, sparse integrity, duplicate axes, annotation
availability and explicitly named channel relations. It skips images, embedding
arrays and uns values. Dense arithmetic uses floating point to avoid unsigned
subtraction underflow. Sparse duplicate entries are reported and summed in a
temporary matrix, without modifying the source.

`tsv.audit_tsv_pair(new_path, total_path)` streams quoted gene-by-cell tables.
It checks matching axes, finite/nonnegative/integer values and new <= total.
It distinguishes a leading gene-ID header from a cells-only header by the first
data row's exact width, reports the layout, and validates every subsequent row.
The cells-only case retains every barcode, including the first.
It never silently fills missing genes, reorders axes, clips negative differences
or drops duplicated identifiers. Fractional inferred values are distinguished
from integer raw-count compatibility.

Outputs are small JSON records. Numerical schema integrity does not establish
annotation truth, independent animals, detection calibration or benchmark
readiness. Actual dataset parsing and full hashes require Slurm; local unit
tests use tiny synthetic data only. Entrypoints: [scripts](../../../../scripts/rna_age/README.md).
