# Independent Baron pancreas audit

`audit_baron_archive(path, plan)` streams four explicitly mapped human members
from the official GSE84133 archive. It never extracts archive paths. Known
human members must be unique flat regular CSV/CSV.gz files. Mouse members are
ignored; no cross-species mixing, relabeling or fake paired conditions occurs.
The three author metadata columns precede the unnormalized UMI count columns.

Check gene-name uniqueness and exact ordered axes, nonnegative finite integer
counts, safe totals, source cell IDs, labels, libraries and per-donor support.
Duplicate source IDs within a donor fail. Bare barcode duplicates are reported
without automatically dropping distinct author cells. Prefix source IDs with
donor ID for unique global IDs. Return CSR counts, metadata, genes and an audit.
All source cells remain; missing labels, zero libraries, numeric-only labels or
insufficient common types set benchmark readiness false. Completion of an audit
does not guarantee a data-ready or externally validated biological benchmark.

This is a single-condition independent cohort; later fitting must implement a
training-only identity-gene panel and leave-one-donor-out protocol. Author type
labels are not physical bulk/FACS truth. Actual data parsing runs only on Slurm.

## Single-condition benchmark adapter

`benchmark.training_reference` builds donor × gene × type training sums after
excluding the whole held-out donor, selects identity genes by training-only
Jensen-Shannon contributions, and returns normalized gene × type × donor
templates plus an audit. It never fabricates paired conditions or uses target
expression in reference construction. The evaluator fixes cohort support and
records RNA-source truth separately from cell-number shares.
