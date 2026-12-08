# Original reference robustness

Run `run.py` only via `scripts/external_baselines/slurm_snapshot.sh`, with the
same three-parent layout, archive cache and native Rscript as
[the donor-refitting entry](../donor_bootstrap/README.md).
Required options also include `--dataset kang|baron`,
`--scenario reference_depth|reference_units`, `--layout-sha256`,
`--storage-root`, `--run-id` and the exact `--expected-source`.

The [frozen protocol](../../configs/deconvolution-reference-robustness-v1.json)
uses five technical seeds and separate molecular-depth and actual-donor grids.
Every run first refits the original all-ones setting and requires exact
partition/prediction/score replay. Real fits, aggregation and PDF/SVG are Slurm
work, with a unique output directory in `runs/deconvolution-reference-robustness`.
All query failures, source exposures, original IDs, integer thinning audits,
fits and original-denominator curve points are saved with a full SHA manifest.

Neither original queries nor scoring truth change. No gene-missingness,
cell-subsampling, technical-cohort or population-CI claim follows from these
two biological reference diagnostics. Seed replicates never increase donor n.

`replot.py` is a separate read-only Slurm entry requiring an exact SHA-pinned
layout of all four original producers/statuses. It preserves original plots and
curve bytes, writes padded PDF/SVG with dataset/intervention titles to a new
`deconvolution-reference-robustness-figures` run, and never refits or rescores.
