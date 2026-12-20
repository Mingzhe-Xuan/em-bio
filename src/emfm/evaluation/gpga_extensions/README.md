# `emfm.evaluation.gpga_extensions`

Drop-in extension modules built directly on top of `emfm.evaluation.count_supported_programs`
and `emfm.models.template_gene_context` without modifying any existing estimator code.

## Capabilities

1. **Arbitrary program-count fitting (`fit_reference_stage`, `fit_single_query`, `fit_panel_with_M`)**
   Wraps the official count-supported MAP-EM (Stage 1) and amplitude-profiled SLSQP
   (Stage 2, with `safe_trial_evaluation=True`) for any program count $M \ge 1$ (where
   $M=1$ reduces cleanly to unadapted fixed-profile multinomial fitting).
2. **Automatic program-count selection (`select_M_lodo_cv`)**
   Reference-only Leave-One-Donor-Out (LODO) pseudo-bulk cross-validation over matched
   multi-donor references ($S \ge 3$ donors) to select $\hat{M} \in \mathcal{M}$ without
   access to target ground truth.
3. **Per-sample uncertainty quantification (`gpga_bootstrap_ci`)**
   Warm-started gene-level nonparametric bootstrap (plus read-level multinomial baseline)
   for per-sample percentile confidence intervals on estimated RNA contributions.
4. **Controlled misspecification & calibration benchmark (`stress.py`)**
   Reproducible stress tests for cell-type-specific shift misspecification ($\rho \in [0, 1]$),
   Negative Binomial overdispersion ($\phi \in [0, 0.5]$), LODO-CV accuracy ($M^* \in \{1,2,4,8\}$),
   and 95% CI empirical coverage.

## Inputs & Outputs

- `source`: sequence of $K$ raw reference count arrays, each of shape `(G, S_k)`.
  `select_M_lodo_cv` requires matched donors across cell types ($S_0 = \dots = S_{K-1} \ge 3$).
- `queries`: 1D `(G,)` or 2D `(N, G)` bulk count array.
- Outputs are NumPy arrays (`rna_contributions`, `ci_low`, `ci_high`, `boot_se`) and
  JSON-serializable summary dicts.

## Usage

```python
from emfm.evaluation.gpga_extensions import (
    fit_reference_stage,
    gpga_bootstrap_ci,
    select_M_lodo_cv,
)

cv = select_M_lodo_cv(source, candidates=(1, 2, 4, 8))
stage1 = fit_reference_stage(source, identity="pancreas", num_programs=cv["best_M"])
ci = gpga_bootstrap_ci(query, stage1, n_boot=200, alpha=0.05, mode="gene")
```

See `scripts/gpga_extensions/README.md` for CLI entry points (`run_synthetic.py` and
`run_real_panel.py`) and `tests/test_gpga_extensions.py` for unit tests.
