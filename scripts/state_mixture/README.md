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
