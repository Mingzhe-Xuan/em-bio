"""Evaluate sampled RNA predictions in the training-defined response space."""

import numpy as np

from emfm.data.prediction_task import project_gene_samples
from emfm.evaluation.distributions import sliced_wasserstein, centered_sliced_wasserstein, rmse


def evaluate_gene_predictions(samples, symbols, training, evaluation, seed=0):
    samples = np.asarray(samples)
    if samples.ndim != 3 or samples.shape[0] != 3 or samples.shape[1] < 1:
        raise ValueError("Exactly three nonempty RNA prediction draws are required")
    if not np.array_equal(symbols, training["feature_symbols"]):
        raise ValueError("Prediction gene identities/order differ from training")
    if samples.shape[2] != training["genes"].shape[1] or not np.isfinite(samples).all():
        raise ValueError("Prediction values/dimensions are invalid")
    projected = [project_gene_samples(values, training) for values in samples]
    distances = [sliced_wasserstein(evaluation["pca_targets"], values, seed=seed) for values in projected]
    centered = [centered_sliced_wasserstein(evaluation["pca_targets"], values, seed=seed) for values in projected]
    return {"projected_sw1_mean": float(np.mean(distances)),
            "projected_sw1_mc_std": float(np.std(distances)),
            "centered_projected_sw1_mean": float(np.mean(centered)),
            "centered_projected_sw1_mc_std": float(np.std(centered)),
            "mean_rmse_selected_genes": rmse(evaluation["genes"].mean(0), samples.mean(axis=(0, 1))),
            "mean_rmse_latent": rmse(evaluation["pca_targets"].mean(0), np.concatenate(projected).mean(0))}
