# Original external-baseline inputs

The module assembles all original Kang16, Baron4, CellBench8 and GSE6 folds.
Biological references contain the actual training cells, excluding the whole
query donor. Native references remain technical pure RNA/expression libraries;
they are never relabelled as biological donors or individual cells.

Every fold stores sparse source measurements, actual type/group axes, original
gene identities, query counts, and permitted calibration labels. Evaluation
truth is in a separate file and is not passed to author inference functions.
Pooled signatures use the unchanged original source counts and pseudocount.
Targets and per-fold evaluation groups remain unchanged.

The bundle is an ignored generated artifact, verified with its complete
source/status/protocol/file manifest before any author method reads it.
