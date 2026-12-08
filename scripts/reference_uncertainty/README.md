# Whole-cohort deletion refits

`run.py` accepts the same SHA-pinned layout, source archive, private R wrapper,
storage root, and dataset as `scripts/donor_bootstrap/run.py`. It validates the
original complete parents before reading biological data. Actual work requires
Slurm and the exact source commit. It writes into a new
`runs/deconvolution-reference-uncertainty/<run-id>` directory, with no parent
changes or replacement of the old empirical-bootstrap pilot.

Example (inside a submitted snapshot):

```bash
python scripts/reference_uncertainty/run.py \
  --dataset kang --layout "$LAYOUT" --layout-sha256 "$LAYOUT_SHA256" \
  --archive-cache "$ARCHIVE_CACHE" --rscript "$PRIVATE_RSCRIPT" \
  --storage-root "$STORAGE_ROOT" --expected-source "$SOURCE_COMMIT" \
  --run-id kang-whole-cohort-delete-one-v1
```

The default original bootstrap plan supplies unchanged input and model pins;
the explicit new analysis choice is deletion without replacement, all original
donors, and full refitting. No draw is silently substituted for an unsupported
bootstrap draw. The output is finite-cohort sensitivity, not a population CI.

`collect.py --producers configs/deconvolution-reference-uncertainty-producers-v1.json`
additionally takes `--runs-root`, `--storage-root`, `--expected-source` and
`--run-id`. It rechecks both exact producer statuses and all artifact hashes,
retains the full 8/4 omission grids, and produces a PDF/SVG comparison figure
in a separate summary directory. Scientific plotting also requires Slurm.
