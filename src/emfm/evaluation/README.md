# Evaluation

`distributions.py` provides sliced Wasserstein-1 distance on a training-defined
continuous space and held-out mean errors. Projection directions and Monte
Carlo seeds are shared between methods. Distances describe sampled expression
distributions; they are not distances between individual causal trajectories.

Projected distances do not establish full-transcriptome distribution accuracy.
Gene-mean error is measured separately after inverse projection. Independent
replicates, not cells, determine the strength of biological replication claims.

## Centered distribution diagnostic

`centered_sliced_wasserstein` subtracts each sample set's own mean before the
same projected Wasserstein calculation. It separates translation error from
shape error. This uses the observed held-out mean as part of metric evaluation;
it does not create a test-mean-corrected deployable predictor. Always retain the
original distribution distance and mean error alongside it.
