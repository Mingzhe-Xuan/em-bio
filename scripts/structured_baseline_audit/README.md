# Structured baseline source audit

This module checks boundary cases of the pinned DSSC and CSCD author code with
tiny synthetic arrays. It does not read benchmark datasets, tune a comparison
against evaluation labels, or produce accuracy results. Linseed receives a
single-query geometry check rather than a full package run.

The source inventory is
[`configs/structured-baseline-audit-v1.json`](../../configs/structured-baseline-audit-v1.json).
Download its original `source_url` files with the optional `--download` command
below, or provide them in
`cache/structured-baseline-audit/<method>/<revision>/<path>`. The verifier checks
sizes, Git blob SHA-1 and SHA-256 before sourcing them. It rejects modified
cached files, mutable branch URLs and paths outside the cache. Keep downloaded
author code outside ordinary Git commits. The audit uses original functions;
it does not patch upstream implementations.

Run from the repository root with R:

```powershell
python scripts/structured_baseline_audit/sources.py --download
python scripts/structured_baseline_audit/sources.py
Rscript --vanilla scripts/structured_baseline_audit/probe.R cache/structured-baseline-audit results/structured-baseline-audit/native-probes
```

Public source retrieval accepts an explicit `--proxy` if required. Use relative
paths as shown when working under a Windows directory with non-ASCII names.

Inputs are the verified source cache and an output directory. Outputs are
`checks.csv`, `package-availability.csv`, and `session-info.txt`. The probes
require base R only. Optional package availability is recorded without
installing dependencies. Full CSCD and Linseed package execution is not covered
by a successful probe report. These fixed fixtures contain eight genes, at most
six types, and at most six artificial bulk columns; they are suitable for local
unit checks. Real preprocessing, fitting, and benchmarking remain Slurm-only.

The probes check DSSC's similarity matrices, native small batch fit, explicit
author normalization and source-only type alignment; CSCD's exact centered
transform expression; and the geometry of Linseed's row normalization. The RNA
mass calculation is an algebraic readout check, not an installed benchmark
adapter. The full DSSC cross-validation grid is inspected but not run.

`checks.csv` distinguishes required checks from exploratory author-code
capability findings. A zero exit status means all required checks passed;
it does not mean every author capability passed. The original six-type
`Row_label` fixture retains `passed=FALSE` when tied maximum correlations
produce incorrect labels. A separate perturbed positive control is also
recorded. The audit does not repair or suppress that upstream helper failure.

The scientific interpretation and original-input eligibility matrix are in the
[audit report](../../docs/research/structured-baselines-audit.md).
