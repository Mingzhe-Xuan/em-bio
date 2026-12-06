# Slurm entry for nested template/gene context

`run.py` takes the same raw/baseline/sampling/regression/initialization/capacity
inputs and independent status files as the prior gene-context entry, plus
`--context-screen` and `--context-status` for that completed study. The new
protocol pins all manifests, producer source commits, protocols and full payload
hashes. It refuses non-Slurm execution before touching actual data.

Use the owned task root and a fresh run ID; outputs are under
`runs/deconvolution-template-gene-context/<run-id>`. Completion requires all
frozen denominators and the original free joint/source-weight replay. All
attempts and convergence failures remain in the artifacts. Previous protocols,
entries and output directories are preserved.
