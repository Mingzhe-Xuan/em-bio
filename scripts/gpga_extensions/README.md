# `scripts/gpga_extensions`

CLI entry points for the `emfm.evaluation.gpga_extensions` modules.

## Scripts

- `run_real_panel.py`: Run reference-only LODO pseudo-bulk CV (`select_M_lodo_cv`)
  and per-sample gene-level bootstrap 95% CIs (`gpga_bootstrap_ci`) on any
  multi-donor `.npz` panel containing `source_0, ..., source_{K-1}` and `queries`
  (plus optional `truth` for held-out RMSE evaluation against fixed $M=4$).
- `run_synthetic.py`: Reproduce the three controlled synthetic studies
  (shared-amplitude misspecification, Negative Binomial overdispersion,
  LODO-CV $M$ selection accuracy, and gene- vs. read-level bootstrap coverage).

## Usage

```bash
# Real panel (e.g. Pancreas / PBMC preprocessed .npz)
PYTHONPATH=src python scripts/gpga_extensions/run_real_panel.py \
  --input path/to/panel.npz \
  --out outputs/gpga_extensions_real \
  --candidates 1 2 4 8 \
  --n-boot 200

# Controlled synthetic benchmark suite
PYTHONPATH=src python scripts/gpga_extensions/run_synthetic.py \
  --out outputs/gpga_extensions_synthetic
```
