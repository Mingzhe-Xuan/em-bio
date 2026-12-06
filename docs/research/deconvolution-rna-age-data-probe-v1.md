# RNA-age deconvolution: frozen first data probe

This is a data-feasibility diagnostic, not a new EM method or a benchmark result.
The biological question is whether changes in labelled RNA in mixed tissue can
be separated into changing cell composition and changing RNA renewal within a
cell type. See the [problem and prior-work audit](deconvolution-rna-age-design-audit-v1.md).

The [frozen configuration](../../configs/rna-age-data-probe-v1.json) selects one
bone-marrow baseline new/total pair (GSM8577499, 18,601,468 compressed bytes) and
one P7 cortex scNT-seq2 H5AD (GSM7945725, 134,600,178 compressed bytes). Their
published filenames and exact sizes were inspected in GEO metadata. No
independent publisher SHA-256 was found; first-seen full-source SHA-256 will be
recorded explicitly as trust on first use, after HTTPS exact-range staging.

Whole-file SHA-256, complete gzip CRC/decompression and all matrix inspection
run under Slurm. The diagnostic checks axes, duplicate identifiers, finite and
nonnegative entries, fractional versus integer counts, zero libraries, sparse
pointer validity, exact new/total alignment, and new <= total. H5AD relations
are tested only if every explicitly named channel exists. Missing or differently
named layers are unresolved semantics, not automatically corrupted biology.
Images, embeddings and uns values are not read.

Scientific readiness additionally requires author-supported cell annotations,
independent biological units and a defensible interpretation/calibration of
the labelling channel. Presence of an annotation field alone does not establish
its truth. BM 0h is an infection baseline, not a no-label background control.
No absent gene is silently set to zero, no negative inferred old count is
clipped, and no inferred cluster is called an author cell-type label. A
successful diagnostic job does not imply benchmark readiness.

All prior methods/defaults remain unchanged. Local tests cover tiny synthetic
HTTP transactions, gzip corruption, sparse/dense matrices and quoted TSVs;
actual numerical matrices stay on the server. Small diagnostic outputs,
producer manifest and independent Slurm exit record must be fully SFTP-adopted
with byte counts and SHA-256 before results are reported. This phase fits no
model and makes no EM-versus-foundation-model claim.
