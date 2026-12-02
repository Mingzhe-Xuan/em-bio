# Correctness tests

Run with `PYTHONPATH=src python -m unittest discover -s tests -v`.
On PowerShell, set `$env:PYTHONPATH = 'src'` before invoking Python.

Tests exercise failure modes that would invalidate the comparison: fabricated
control identity, mismatched sample annotations, incorrect replicate grouping,
boundary errors in primary hash QC, and ambiguous observation alignment.
Synthetic fixtures are deliberately small; scientific performance is evaluated
separately on held-out experimental conditions.

Condition-adapter tests additionally protect train-only dose scaling and
explicit label coverage: an unrepresented query may not silently become a
control prediction. They do not execute a foundation model or validate its
scientific accuracy.
