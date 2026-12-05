# Frozen count-prediction global barcode bootstrap

`run_uncertainty.py` evaluates the already completed observed-count study with
the independent [protocol](../../configs/lineage-count-uncertainty-v1.json).
It requires Slurm, exact submitted source, a pinned input completion manifest,
and full SHA-256 verification of all frozen input artifacts. It then reads the
selected held-out prediction rows and their per-task point NPZ files. Every
paired method must use identical barcode order and observed late counts, and
saved point NLL must match the original group scalar.

Five thousand seeded multinomial draws resample **unique global barcode
columns**, sharing weights across every domain, retention level, mask, and
method. Seven fixed comparisons yield 24 task-level intervals each, four
domain-macro retention summaries, one macro over the 18 masked task levels, and
one macro over all 24 levels. Technical masks are averaged within a level and
retention one is counted once. Empty bootstrap cohorts are reported as invalid
draws and propagate to aggregates; they are never replaced.

```bash
python scripts/lineage_count_uncertainty/run_uncertainty.py \
  --inputs /TASKROOT/runs/lineage-observed-study/lineage_observed_study_20261206_v1 \
  --storage-root /TASKROOT --run-id lineage_count_uncertainty_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

Use the unchanged isolated NumPy environment, initially CPU1/4GiB/five minutes.
Outputs are the protocol/source receipt, scalar interval summaries, full draw
arrays and shared cluster counts in NPZ, and a completion SHA manifest. All real
point reads, bootstrap calculations, and batch hashes run in Slurm. Local tests
use tiny deterministic mathematical fixtures; adopted real NPZ stays opaque.

The evaluator estimates held-out uncertainty conditional on the fixed fitted
predictors/K and observed domains. It does not refit models, add independent
biological replication, quantify training variance, or establish FM superiority.
