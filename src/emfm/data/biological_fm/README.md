# Source-only biological FM roles

This optional adapter prepares the original Kang/Baron reference cells and
unlabeled query pools for the existing frozen-kernel, State LoRA and native
Geneformer pseudomixture baseline classes. It does not modify the completed
CellBench/GSE220605 pipelines or substitute the weaker frozen NNLS control.

`biological_task` accepts only original source counts, donor/type axes, queries,
gene IDs and explicit non-outcome identities. Evaluation truth is not an input.
It sums observed reference cells per actual donor/type, conserves their counts,
keeps all original query counts and feature IDs, and assigns only known pure
one-hot source labels. Query labels are NaN. Grouped source pools are not new
biological samples. There are zero real mixed training/calibration labels.

One actual source donor is held out in full for inner validation, selected by a
fixed SHA rule independent of counts, query outcomes and condition. Paired Kang
conditions use the same donor rule. At least two actual inner training donors
must remain; absent or unsupported donor/type blocks fail instead of acquiring
invented counts. Final training uses all permitted source pools; no query donor
enters any reference. The returned role arrays also supply the existing native
pseudomixture input interface with empty calibration sets.

Pure held-out source labels test source generalization and do not provide real
mixed validation labels. This limitation must accompany downstream biological
FM results. The generating pseudo target and biological scoring target are
panel RNA shares; no nominal cell/RNA-mass conversion is fitted. Model-native
gene mapping/tokenization and task-specific budgets remain separate verified
stages. Preparing these inputs alone is not a completed FM comparison.

Output is a sparse count matrix, read-only typed role/identity arrays and a
source-row pooling audit. All actual aggregation and cache preparation run in
Slurm; local tests use small artificial matrices only.

`cache.py` checks the complete successful producer, all file digests, original
16/4 case scope, whole-donor role separation, pure one-hot source targets and
NaN query targets before the optional original native controls can fit.

`native.py` loads the exact prepared and native producers using committed source,
status and full artifact hashes, requires the same ordered20 case identities,
and verifies captured State row IDs, protein IDs, masks and weights. Original
case positions determine adaptation seeds even when a diagnostic selects only
the first Kang and Baron entries. It never opens evaluation truth.
