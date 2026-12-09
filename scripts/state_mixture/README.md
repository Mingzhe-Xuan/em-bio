# Independent-cell state-mixture validation

`run.py` uses the original fixed-RNA parent's pinned layout and method manifests,
with a separate plan and output category. It first replays the full original
control reference, query, source cells, and saved program/RNA readout. It then
splits only the held-out donor's cells; no half enters training.

```bash
python scripts/state_mixture/run.py \
  --layout "$LAYOUT" --layout-sha256 "$LAYOUT_SHA256" --donor 101 \
  --source-cache "$SOURCE_CACHE" --archive-cache "$ARCHIVE_CACHE" \
  --rscript "$PRIVATE_RSCRIPT" --storage-root "$STORAGE_ROOT" \
  --expected-source "$SOURCE_COMMIT" --run-id state-mixture-101-v1
```

Real data preparation and all fitting require Slurm. Each of the eight original
donors has all five RNA-state strengths, five original noise draws and six
unchanged methods. Use the existing complete-grid fixed-RNA collector with the
new plan and all eight new pinned producers. Never merge these new points into
the old mechanism results or main accuracy table. The original evaluator's new
`query_builder` keyword defaults to its original generator.

`summarize.py --layout <all-eight-producer-layout> --layout-sha256 <sha>` also
takes `--storage-root`, `--expected-source`, `--run-id` and optionally `--plots`.
It requires successful exact statuses and all artifact hashes for all eight
original donors, and produces separate complete accuracy/excess-error and false
composition-drift figures. Failed methods/points remain in the full denominator.

The optional `--plan configs/deconvolution-state-mixture-strong-blend-v1.json`
appends both native BLEND full-RNA settings to the same six original methods.
All eight original donors, 200 generated queries, five strengths/noise seeds,
whole-donor exclusions, RNA quotas, fitting budgets and original producer pins
remain unchanged. Use eight new full donor run IDs and the same complete-grid
collector. Before adopting comparisons, verify all original query hashes and
the six old method outputs against the original producers. This is additional
baseline coverage on the existing mechanism experiment, not another benchmark
or an independent cohort. Keep the original six-method experiment and every
failed or adverse extended point.

For this strong-control extension use `summarize_blend.py`, supplying
`--layout`/`--layout-sha256` for all eight new producers and
`--original-layout`/`--original-layout-sha256` for the complete original eight.
It first audits all sixteen producer manifests/statuses/artifacts and verifies
the actual original 200 queries and six-method outputs. Only then does it call
the unchanged complete-grid area/drift/plot functions. The numerical replay
proof is saved in the same output manifest. `summarize.py` remains unchanged
for the original experiment; all actual replay and aggregation require Slurm.

For already queued producers, `summarize_blend_after_complete.py` accepts a
SHA-pinned `--roster` mapping every original donor to its exact `job_id`,
`source`, `directory` and durable `status`, with `--roster-sha256`. Submit it
after successful completion of all eight jobs. It also takes the original
layout and SHA, storage root, expected source, run ID and optional `--plots`.
It validates all eight terminal identities and every producer artifact before
freezing an independent layout and calling the same replay-gated summary.
There are no new fits, altered query axes or successful-subset summaries.
