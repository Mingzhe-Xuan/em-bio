# Native MuSiC2 comparison

This isolated module preserves prior baseline adapters and all original inputs.
`contracts.py` validates whole-donor exclusions, real source groups, original
state-grid roles and explicit cell-to-RNA units. `native.py` invokes the pinned
author functions; all author files must match the frozen config hashes.

MuSiC2 requires two-condition bulk cohorts. Original single-condition main
folds are not relabeled as MuSiC2: MuSiC initial estimates are reported separately.
The existing state challenge supplies five control and twenty positive-strength
queries per held-out donor. A declared reference-auxiliary setting adds actual
training-donor control/stimulated aggregate counts, with additional condition
expression budget disclosed. No evaluated query, composition or panel changes.

Native cell fractions and source-yield RNA readouts are both retained. The
latter assumes reference mean cell RNA yields transfer to the query; it does
not establish target cell counts or recover unknown state-specific RNA yields.
Actual fits and metrics run in immutable Slurm snapshots. See
[scripts](../../../../scripts/music2_baseline/README.md) and
[config](../../../../configs/music2-baseline-v1.json).

Early archived fold JSONs contain a deprecated
`native_cell_fraction_MSE_descriptive_only` field comparing different units.
It is not cell-fraction accuracy and is never used in the reported RNA RMSE.
Future writers omit it; original archives and native probability matrices are
preserved. Missing native DE lists are distinct from explicitly returned empty
lists, and are reported as unavailable rather than zero.

`recovery.py` supports only the known null-list post-fit export error, under an
explicit collection flag. It verifies and reads the completed native result
without refitting, preserves the original failed export, and never recovers an
unrelated fitting error or substitutes a successful query subset.
