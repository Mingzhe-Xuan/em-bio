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

`strong_blend.py` independently adds both native BLEND settings to this same
8/4-donor deletion design. Its separate plan pins the original three inputs,
completed M4 refit producers 3936/3937 and full native BLEND producers 3965/3964.
Supply `--dataset`, `--layout`, `--layout-sha256`, `--source-cache`,
`--archive-cache`, `--rscript`, `--storage-root`, `--expected-source` and
`--run-id`. The complete seven-parent layout and every artifact are audited.
Use the proven task-private R/Makevars loader and exact native author budgets.

All-source anchors must replay before any deletion fits. M4's actual completed
full refits are reused with exact per-context reference/signature hashes;
BLEND gets a fresh single-query native fit per context and setting. Outputs in
`deconvolution-reference-uncertainty-strong-blend` include both original query
estimands, all failures, native traces, prediction drift and complete ranges.
These are finite-reference sensitivity results, not population intervals.

After both queued strong-reference producers finish, use
`collect_strong_blend.py --storage-root "$STORAGE_ROOT" --expected-source "$SOURCE_COMMIT" --run-id <new-summary-run>`
in Slurm. The frozen producer roster names both original jobs. It audits all
artifacts, replays every prediction/MSE, original weight and both full deletion
effect grids from query rows, then draws one complete two-estimand PDF/SVG figure
for each BLEND setting. Incomplete comparisons retain null full ranges and
explicitly marked failed units. Original EMixed figures and all fit producers
remain unchanged.
