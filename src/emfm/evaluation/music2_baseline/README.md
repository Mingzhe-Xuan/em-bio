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
