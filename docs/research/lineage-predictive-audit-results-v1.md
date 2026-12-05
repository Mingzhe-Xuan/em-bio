# Released-count prediction: real input coverage audit

The six predeclared observational tasks have usable training and test coverage.
Strong thinning leaves small test sets, so this is sufficient for an exploratory
count-prediction experiment, not for a strong biological or model-superiority
claim. No estimator or foundation model was fitted in this audit.

Run 3505 completed with exit code zero using source
`6801adc33bb6b2d55b0560a5ec558538396b9a31` and the unchanged
[audit protocol](../../configs/lineage-predictive-audit-v1.json). All 14 output
and receipt artifacts were adopted by temporary-file SFTP with full SHA-256
verification. The input consists of 130,887 metadata-aligned cells and 5,864
released barcode columns; no library rows are outside the declared partitions.
Both source-asset hashes match the earlier adopted input audit. RNA was not
read. The [task note](lineage-predictive-thinning-v1.md) defines the target and
the conditional observation-channel identity.

## Baseline coverage

Only early counts of at least two determine eligibility. All future zeros stay.
Folds are global barcode hashes, shared across every task and mask. `Well` sets
and library-name partitions are observational domains, not verified independent
physical cultures. Shared barcodes prohibit treating task rows as independent
biological replicates or pooling their counts as unique clones.

| Task domain | Eligible barcode rows | Train | Validation | Test | Future zero among eligible | Maximum early / late count |
|---|---:|---:|---:|---:|---:|---:|
| LSK-prefix, well set 1 | 780 | 464 | 163 | 153 | 194 | 8 / 37 |
| LSK-prefix, well set 2 | 920 | 552 | 192 | 176 | 239 | 8 / 39 |
| LK-prefix, well set 1 | 343 | 225 | 66 | 52 | 104 | 31 / 93 |
| LK-prefix, well set 2 | 363 | 226 | 66 | 71 | 106 | 38 / 85 |
| Unprefixed-d, well set 1 | 301 | 168 | 61 | 72 | 117 | 20 / 45 |
| Unprefixed-d, well set 2 | 494 | 295 | 97 | 102 | 170 | 51 / 88 |

The maxima describe all released columns in each domain, not fitted parameters
or biological size bounds. A fixed early-count support of 2–8 would fail on
several domains. Its prior simulated role must not be silently carried into
this real prediction task.

## Test coverage after additional observation loss

Entries below are the minimum–maximum eligible test barcode rows over five
saved nested technical masks. At retention one all five masks are identical;
they count as one baseline, not five independent evaluations.

| Task domain | Retain 1 | Retain .75 | Retain .5 | Retain .25 |
|---|---:|---:|---:|---:|
| LSK-prefix, well set 1 | 153 | 103–125 | 51–77 | 21–27 |
| LSK-prefix, well set 2 | 176 | 127–138 | 66–89 | 23–30 |
| LK-prefix, well set 1 | 52 | 41–46 | 32–36 | 15–18 |
| LK-prefix, well set 2 | 71 | 58–66 | 43–49 | 24–34 |
| Unprefixed-d, well set 1 | 72 | 52–60 | 34–38 | 10–20 |
| Unprefixed-d, well set 2 | 102 | 84–92 | 62–70 | 29–36 |

The full scalar inventory also records training/validation coverage and future
zeros for every mask. Cohorts change with retention because eligibility is based
on the retained early count. Any later risk comparison must report these
denominators. Reusing masks or task domains does not create new biological
replication; uncertainty should respect global barcode dependence.

## Decision

Proceed to a separately configured, full-support observed-count predictor and
strong count-regression controls. The next
[optional estimator hypothesis](lineage-observed-mixture-hypothesis-v1.md)
avoids the uncalibrated physical capture parameters and finite initial-size
support of the earlier family model. Its assumptions, likelihood controls,
failure conditions, and transport ablation must be fixed before real scoring.

This audit establishes an executable data route. A real fitted prediction,
matched RNA/FM comparison, out-of-dataset confirmation, and a substantive novel
method remain outstanding.
