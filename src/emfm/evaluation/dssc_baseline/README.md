# Optional DSSC task adapter

This module is separate from the existing external-baseline providers. It sees
only the original actual pure reference libraries, type labels and permitted
multi-bulk expression batch. It never receives calibration or evaluation
composition labels. `source_profile` and `preprocess` produce source-ranked
fold-change markers and panel CPM, optionally requiring query-expression
detection support before ranking; `reference_assignment` aligns components
using reference expression; `readouts` exposes author coefficients, reconstructed
panel RNA, and source-retained-mass extrapolation to the fixed original panel.
`fit` invokes the immutable author R core and records its CV/final budgets.
`summary.py` enforces complete and unique original fold denominators for every
declared readout, with capped or failed folds preventing a complete RMSE.

The retained-mass extrapolation assumes type-specific source RNA shares transfer
to the target. It is a declared task readout, not a new biological observation.
It leaves original calibration roles and denominators unchanged. See the
[runner documentation](../../../../scripts/dssc_baseline/README.md) and
[fixed protocol](../../../../configs/dssc-comparison-v1.json).
