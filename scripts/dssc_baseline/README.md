# DSSC comparison before manuscript adoption

Run the pinned author `DSSC` and `cross_validation` functions on the existing
CellBench eight folds and GSE220605 six folds. Kang/Baron's singleton query
inputs cannot supply bulk-derived gene correlations and are not augmented here.
No manuscript, figure, main table or existing provider is modified.

The [fixed protocol](../../configs/dssc-comparison-v1.json) declares the
source-only top-100-per-type twofold marker rule, actual-library mean CPM,
query-expression variance filter, two-fold/eight-candidate quick-CV example
budget and final 3000-iteration cap / 1e-8 threshold. The quick search performs
16 native fits per fold. This is the author's published quick search, not its
default 216-candidate search. It is a task adapter using supplied signatures,
not a reproduction of the author's single-cell marker-discovery pipeline.

`core.R` sources the unmodified core. Its explicit auxiliary changes are exact
reference-correlation assignment for at most six types (avoiding the audited
tied-maximum label bug) and the equivalent base-R score helper (name alignment,
three-decimal expression rounding, then four-decimal RMSE/Pearson).
Neither uses mixture labels. All grid candidates, including disabled structural
penalties, are retained in `cv.csv`; the selected penalties are disclosed.

The [adapter](../../src/emfm/evaluation/dssc_baseline/README.md) returns three
readouts; the primary uses reconstructed RNA and source retained-panel mass.
The runner applies the existing permitted training calibration and then loads
evaluation labels. All outputs, capped fits and exceptions are retained. Only
complete original denominators qualify for a dataset-level score. Per-fold job
summaries must be aggregated over all eight or six folds before comparison.

Real execution requires Slurm via `scripts/external_baselines/slurm_snapshot.sh`:

```bash
python scripts/dssc_baseline/run.py --input ORIGINAL_INPUT_BUNDLE \
  --input-status ORIGINAL_JOB_RECEIPT --source-cache AUTHOR_CACHE \
  --rscript TASK_RSCRIPT --output UNIQUE_OUTPUT --dataset cellbench
```

Optional `--diagnose-only` performs input diagnostics; `--fold` selects an exact
original fold directory for independent Slurm jobs. Neither creates new folds.
The original bundle and receipt are fully hash checked. Outputs include config,
folds, native CV/fit records, raw and calibrated predictions, calibration gains,
R session/resources, and a completed artifact manifest. Generated data and logs
stay outside Git. See [source pins](../../configs/structured-baseline-audit-v1.json).

`aggregate.py` validates every original per-fold producer and its Slurm receipt,
rechecks every artifact hash, replays prediction MSEs, and requires all eight
and six outcomes before a complete dataset RMSE. Capped fits remain explicit
and prevent a complete score. Its fitting-source argument pins the original
fit commit independently of later aggregation-only source changes.

The original v1 pilot is retained: sparse marker rows can become all zero in
the author's random CV masks, producing undefined correlations. The separate
v2 protocol adds an optional expression-only support filter before source
ranking: a marker must have observed counts in every permitted bulk column.
This is transductive expression preprocessing, not source-only eligibility or
composition supervision. The marker ranking remains source based. Original
v1 behavior is preserved when the option is absent. The R wrapper records
the exact native random-mask support and checks finite graph inputs before CV.

The separate v3 structural sensitivity retains identical v2 inputs, seed and
readouts. It restricts the same quick grid to positive sample/gene penalties
(.001 each) and selects reference penalty 1000 or 0 using only source PCC.C.
This adds four native CV fits per fold and an independent final fit. It does
not replace v2, whose unconstrained quick CV selected zero structural penalties
on every fold. Both results must remain visible; neither is the full default
216-candidate search.

The v4/v5 four-dataset protocols retain the respective v2/v3 technical settings.
For each biological singleton fold only, 32 deterministic expected-expression
mixtures are derived from its already allowed complete training donor/type
reference profiles using a fixed Dirichlet(1) RNA-weight design. They provide
reference-derived bulk-like columns for the unchanged DSSC core. Their design
weights are provenance only, not native fitting labels. The original query
donor must be absent, and its original query remains the only evaluation row.
The runner removes all anchor predictions before calibration and scoring.
This is a separately declared reference-augmented task adaptation, not native
inference from an observed biological bulk cohort. No new benchmark or extra
query-label budget is introduced. All 16+4+8+6 original folds are retained.
