# Full MuSiC / MuSiC2 comparison

`run.py --kind toy|main|state|clinical` runs the original frozen tasks. Clinical
outputs preserve original predictions and include the original downstream plan,
metadata and measured flow so that `scripts/downstream_applications/analyze.py`
can apply the same endpoints and subject subsets. `efficiency.py` uses the existing
formal cold/warm provider protocol on one complete original fold per dataset.
`reference.py` replays every original biological anchor before deleting real
training donors, preserving the original query and gene panel. `collect.py`
validates source-specific receipts and producer seals, replays scores and applies
the existing paired-unit and state-grid analyses. Failed settings retain their
full denominators and have no successful-subset score.
`package.py` creates a compact, sealed SFTP bundle with the completed evaluation
and source-specific receipts. Packaging runs under Slurm and leaves all producer
artifacts untouched. Transfer adopts only temporary downloads that pass full
SHA-256 checks; generated evidence bundles stay outside Git.
`matched_efficiency.py` is the primary efficiency confirmation: all four GPGA,
DSSC, MuSiC and MuSiC2 pipelines alternate within one exclusive allocation,
three fresh-process cold runs and five fresh fixed-input fits per method and
dataset. Cold startup includes Python; native R startup remains charged. The
earlier standalone MuSiC-family timing jobs remain separate diagnostics.
The optional `package.py --normalize-warm-boundary` reports the recorded native
query stage for every method, excluding calibration training from all warm
latencies. Cold startup continues to include calibration. Original stage records,
predictions and raw summaries are retained unchanged.
Every invocation requires an immutable Slurm snapshot. All paths are explicit CLI
arguments; see `--help` for required author cache, R executable and task library.

`native.R` is the unit-aware source-pinned R entry point used by the Python
[adapter](../../src/emfm/evaluation/music_major/README.md). All real fitting,
evaluation and preprocessing run only in immutable Slurm snapshots.

Reference-derived controls and optional case probes are declared statistical
adapters, not the original clinical-control input. Native known-condition
MuSiC2 and the unchanged MuSiC base step remain distinct result settings.
All finite-budget outputs, native stop flags, failures and information budgets
must be retained. Shared matched-condition predictions are not counted twice
as independent evidence. Preserve all original data, estimators and results.
