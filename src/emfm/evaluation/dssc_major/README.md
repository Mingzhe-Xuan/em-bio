# DSSC major-comparator evaluation

This separate module preserves all earlier `dssc_baseline` settings. `core.py`
constructs source-ranked marker candidates, checks exact native masked support,
selects parameters using declared source-reference recovery scores, and converts native
outputs to the original RNA target. The full paper and code lambda grids are
both covered by one union search; selectors are fixed before outcomes.

The shared panel has finite variation for the literal upstream two- and
five-fold entry masks, including native R recycling for nondivisible sizes.
This removes the earlier requirement that a marker be detected in every bulk.
No query composition or clinical phenotype participates in filtering/tuning.
Native CV fits masked unlabeled query expression; its scoring target is the
training reference. Reference-only CV inputs apply to the separately declared
query-count diagnostic, rather than to the default native workflow.
Initializations vary only the final native fit, not the selected panel, anchor
design or hyperparameters. Capped fits remain distinct from qualified fits.

`workflow.py` evaluates a complete native grid on an actual unlabeled cohort,
extends frozen clinical predictions without overwriting any original array,
and verifies every saved measured-state count hash. `efficiency.py` rebuilds
the exact original GPGA reference from actual source groups and replays its
partition before comparing fresh-process timing. No external phenotype or
composition target is passed to either model.

`fixed_signature.py` supplies a deterministic NNLS control. Its readout uses
reconstructed RNA mass and the frozen source retained-panel fraction, rather
than treating unscaled coefficients as original-panel RNA. Signature-column
rescaling leaves the final RNA contribution unchanged.

`certified.py` is an optional exact search optimization for the author's
rounded source-Pearson criterion. An exact score of1 in the first zero-graph
block proves that later candidates cannot beat the earliest maximum. Preserve
each original reference-grid order; use the complete original search when no
ceiling is reached. This changes neither the selected parameters nor DSSC's
updates. Exhaustive benchmark results are retained; it is not a new model.

The original external GSE input bundle labels individual pure libraries, while
native GPGA groups them by source. Rebuild these groups using the frozen
program audit's exact type/group/source-library IDs, with full one-to-one
library coverage, before replaying the reference and partition. CellBench's
external input already carries its mRNA-amount group labels.

Use [the scripts](../../../../scripts/dssc_major/README.md) and
[fixed plan](../../../../configs/dssc-major-v1.json). Real data runs require
Slurm and immutable source snapshots; generated arrays and logs stay ignored.
