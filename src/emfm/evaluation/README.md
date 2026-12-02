# Evaluation

`distributions.py` provides sliced Wasserstein-1 distance on a training-defined
continuous space and held-out mean errors. Projection directions and Monte
Carlo seeds are shared between methods. Distances describe sampled expression
distributions; they are not distances between individual causal trajectories.

Projected distances do not establish full-transcriptome distribution accuracy.
Gene-mean error is measured separately after inverse projection. Independent
replicates, not cells, determine the strength of biological replication claims.
