# Slurm RNA-sampling context experiment

`run.py` requires Slurm, the exact submitted source, the owned storage root, a fresh run ID, the frozen `configs/deconvolution-rna-sampling-context-v1.json`, and four input/status pairs: original raw data, original baseline screen, context eligibility, and normalized coupled screen. All completed input manifests, independent terminal records and full artifact SHA are checked on the compute node before fitting.

The output includes 352 attempted fits/predictions, original baseline replay, reference-only yield diagnostics, all Q/likelihood/gate traces, fraction errors by donor/type and convex free-family optimization bounds. Secondary calibrated cell numbers require the explicit yield-transfer assumption; there is no unconditional identification or new-method claim. Generated data/logs/results stay outside Git. Numerical dependencies reuse the existing numeric environment.

For the separate optional numerical regression use `--plan configs/deconvolution-rna-sampling-context-direct-v2.json` and a new run ID. It retains every pool/setting, runs direct optimization only (176 attempts), enables the normalized-trial objective extension and writes an exception report. The v1 plan/default entry remains unchanged. This does not certify global optimization or establish model efficacy.
