# Paired-response deconvolution preparation

`paired_training_counts` aggregates only donors other than an explicit held-out
donor into donor x condition x gene x type counts. Every retained donor has
both condition/type sources. `choose_genes` ranks identity and response
Jensen-Shannon gene contributions using only these training counts and a
frozen minimum count threshold. Neither function uses held-out expression.

`normalized_reference` adds an explicit per-gene pseudocount to each source,
normalizes within each donor/condition/type, then averages donors equally.
The two endpoints retain one aligned selected-gene/type axis.

`observed_pool` sums disjoint observed cell groups without fitting or generating
expression from the tested model. It reports both selected-gene UMI origin
shares and cell-count shares; these are different targets. It does not provide
physical bulk truth or independent RNA-yield calibration.

Actual source aggregation/selection/pooling must run on Slurm. Local unit
fixtures are tiny. This module never reads a real data path or changes old
deconvolution implementations. Selection budgets, smoothing, retained types and
target recipes belong to a separately frozen experiment protocol.
