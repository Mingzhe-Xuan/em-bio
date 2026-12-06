# RNA-age actual source and schema audit: first results

Slurm job 3632 ran source `fa4791a4d6ccc0943f6534fbcd2529c9e5e937bb` and
exited 0. The complete diagnostic took 9.46 seconds. Eight generated diagnostic,
manifest and independent status/submission files (40,385 bytes) were SFTP
adopted with full sizes and SHA-256. All three official sources passed complete
first-seen SHA-256 and gzip CRC/decompression. These are first-seen digests, not
independently published checksums.

| Asset | Compressed bytes | First-seen SHA-256 |
|---|---:|---|
| GSM8577499 BM new | 6,389,045 | `2748464d6fc5a9e57b05c722a2ea8b1803a7f2548676bb437c84b5d2099e062a` |
| GSM8577499 BM total | 12,212,423 | `9807e3595d19d5ee403bc3b2037914aca3c92e9b10a061a50b95e49f74dfc0db` |
| GSM7945725 P7 cortex H5AD | 134,600,178 | `5e39e8639f16b9b15bc9e1fe0fa56d6100ccce95d36463e647ed8ec3de9d1b58` |

Producer manifest SHA-256:
`a0a2b2984570b919c63b385aba6d193d3effb87229b008a635c1c794704a7ac7`.
Independent exit-record SHA-256:
`66c82cd4b1b4dd37d95303ec235a2d0190a731e9e7e4ba32ad08157265c47026`.
The [protocol](deconvolution-rna-age-data-probe-v1.md) and
[original plan](../../configs/rna-age-data-probe-v1.json) remain unchanged.

## P7 cortex is numerical data, but lacks required biological labels

The actual H5AD contains **5,010 cells by 36,469 genes**, with unique nonmissing
axes. All 14 audited matrices are sparse CSR, finite and nonnegative, with no
duplicate sparse entries. X contains 16,234,976 integer counts; `layers/total`
contains 17,580,361. X must therefore not silently be used as the total channel.

| Selected actual layer | Count sum | Fractional entries | Zero cell libraries |
|---|---:|---:|---:|
| `labeled_TC` | 4,370,518 | 0 | 0 |
| `unlabeled_TC` | 13,209,843 | 0 | 0 |
| `labeled_TC_est` | 6,188,678.90 | 796,722 | 2,377 |
| `unlabeled_TC_est` | 9,759,655.12 | 796,722 | 2,377 |

The estimated layers are fractional model outputs, distinct from the integer
call-count layers. Their zero cell libraries cannot be assumed to represent
true biological zero renewal. The current audit has not checked whether those
zero-cell masks coincide with missing calibration values.

The only obs columns are `p_c_TC`, `p_e` and `total_TC_alpha`.
`p_c_TC` has 2,368 missing entries; `total_TC_alpha` has 2,377. There is no obs
cell-type annotation, cluster, donor or animal identifier. The file's uns group
is empty; embedding and image arrays were not read. GEO identifies the library
as P7 cortex replicate 1, but does not provide cell-level biological annotations
inside this H5AD. No cell type or independent animal truth was inferred.

The original candidate relation spliced+unspliced=total fails at 1,055,259
entries. An `ambiguous` layer is present with exactly that many nonzero entries.
This is evidence to check the full three-channel accounting, not a reason to
call the dataset corrupt. Simple aggregate sums do not prove entrywise channel
identities. Those identities require the follow-up audit below.

## Bone-marrow table parsing has not yet established numerical integrity

Both bone-marrow gzip sources passed source integrity, but the first table
parser stopped with `TSV width/gene-ID mismatch`. Its original convention
required a leading gene-ID header. The failure is preserved and is not an
estimate of missing cells, a zero expression matrix or proof of corrupted data.

The follow-up parser explicitly distinguishes a leading gene-ID header from a
cells-only header by the first data row's exact width, reports which layout was
used and validates every row. In a cells-only header it retains the first cell
barcode. The new synthetic layout test includes mixed layouts across new and
total tables, malformed widths and empty tables.

## Frozen follow-up and scientific consequence

The [follow-up plan](../../configs/rna-age-data-probe-v2.json) pins the three
original first-seen source SHA-256 values and both first-probe manifest/status
digests. It reuses immutable cached sources, records a new producer/run, checks
the actual raw TC channels and three-part splicing identity, and tests the
bone-marrow pair with explicit table layout handling. The first diagnostic and
original plan are retained. No additional source download is required.

At this stage the candidate is **not benchmark-ready**. Raw channels may support
an observed-tag model once entrywise identities are established, but the
proposed composition/renewal task additionally needs sourced cell labels and
biological units. Corrected RNA ages are not independent truth. No actual
RNA-age EM fit or FM comparison was performed. The
[conditional-EM mathematical fixture](deconvolution-rna-age-conditional-hypothesis-v1.md)
remains a separate optional hypothesis, not a result on these data.

## Follow-up result: exact raw channels, remaining annotation and inference gaps

Slurm job **3633** ran source `5f40106668250022d75a726676d31be2c8de2198`,
exited 0 and finished in **72.00 seconds**. All three input digests matched the
frozen first-probe values. Eight output/manifest/status/submission artifacts,
48,556 bytes, were fully SFTP-adopted with SHA-256. The producer manifest digest
is `91486827c2d5e596887f6c15ea7259a91dfca9dd64df34f058f7000418263f3e`;
the independent exit-record digest is
`711c582403e6ecc72d05fcf6deeb4352895addc519e25e7c8a093cb76b36b487`.

For P7 cortex, the following identities now pass **entry by entry** with zero
violations:

- `labeled_TC + unlabeled_TC = total`; both are integer subsets of total.
- `X_l_TC + X_n_TC = X`.
- `spliced + unspliced + ambiguous = total`.

Thus a raw **observed positive-call**/negative-call count model is numerically
supported for the first pair. This is not a calibrated true-new/old-RNA model.
X differs from total at 789,385 entries. The estimated positive/negative layers
fail to sum to total at 1,216,917 entries; they must not silently replace the raw
integer pair. The inferred positive layer is a subset of total numerically,
but remains fractional and lacks verified calibration for every cell. The
cell-type/animal annotation gap remains unchanged.

The bone-marrow pair contains **8,728 cells and 22,699 genes**, with unique
nonmissing cell headers. New has a leading gene-ID header; total has a cells-only
header. All barcodes were retained. The gene identifier sets are identical and
unique, but their row orders differ; only five corresponding row positions had
the same gene. No implicit reordering, zero filling or incorrect rowwise
new<=total assertion was performed. A future use would require explicit
bijection-based alignment and a recorded reordered view.

More consequentially, BM new contains **189,598 fractional entries** (sum
3,661,600.64); total has integer entries (sum 20,539,334). Neither channel has
negative/nonfinite values or zero cell libraries. These facts do not establish
that the new channel consists of observed positive calls. This public pair
therefore does not yet qualify as raw binomial input for the conditional EM.
Alignment alone would not resolve the measurement semantics.

The source audit is complete; the biological benchmark remains **not ready**.
No actual RNA-age model was fitted. The next useful action is to locate a
dataset with sourced cell annotations, independent biological units and raw
complementary channels, rather than infer missing truth or treat posterior
counts as observations. All original failures, controls and optional methods
remain available for later ablations.
