# Full MuSiC / MuSiC2 comparison

`run.py --kind toy|main|state|clinical` runs the original frozen tasks. Clinical
outputs preserve original predictions and include the original downstream plan,
metadata and measured flow so that `scripts/downstream_applications/analyze.py`
can apply the same endpoints and subject subsets. `efficiency.py` uses the existing
formal cold/warm provider protocol on one complete original fold per dataset.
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
