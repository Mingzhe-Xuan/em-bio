"""Evaluate sampled RNA predictions in the training-defined response space."""

import numpy as np

from emfm.data.prediction_task import project_gene_samples
from emfm.evaluation.distributions import sliced_wasserstein, centered_sliced_wasserstein, rmse


def replicate_distribution_scores(projected_samples, evaluation, seed=0):
    """Equal replicate weights; these point scores do not provide a biological CI."""
    if 'replicate_ids' not in evaluation:
        return {}
    labels = np.asarray(evaluation['replicate_ids'])
    observed, samples = np.asarray(evaluation['pca_targets']), np.asarray(projected_samples)
    if (observed.ndim != 2 or not len(observed) or not np.isfinite(observed).all()
            or labels.shape != (len(observed),) or labels.dtype.kind != 'U'
            or any(not x or x.lower() in ('na', 'nan', 'none') for x in labels)
            or samples.ndim != 3 or samples.shape[0] != 3 or not samples.shape[1]
            or samples.shape[2] != observed.shape[1] or not np.isfinite(samples).all()):
        raise ValueError('Three finite draws and aligned complete replicate labels required')
    rows = []
    for label in sorted(set(labels)):
        target = observed[labels == label]
        sw = [sliced_wasserstein(target, draw, seed=seed) for draw in samples]
        centered = [centered_sliced_wasserstein(target, draw, seed=seed) for draw in samples]
        rows.append({'replicate': label, 'observed_cells': len(target),
            'projected_sw1_mean': float(np.mean(sw)), 'projected_sw1_mc_std': float(np.std(sw)),
            'centered_projected_sw1_mean': float(np.mean(centered))})
    return {'projected_sw1_replicate_macro_mean': float(np.mean([r['projected_sw1_mean'] for r in rows])),
            'centered_projected_sw1_replicate_macro_mean': float(np.mean([r['centered_projected_sw1_mean'] for r in rows])),
            'replicate_point_scores': rows}


def selection_score(metrics, mode):
    key = {'pooled': 'projected_sw1_mean', 'replicate-macro': 'projected_sw1_replicate_macro_mean'}.get(mode)
    if key is None or key not in metrics or not np.isfinite(metrics[key]):
        raise ValueError('Requested selection metric absent or nonfinite; replicate labels required for macro')
    return float(metrics[key])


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
            "mean_rmse_latent": rmse(evaluation["pca_targets"].mean(0), np.concatenate(projected).mean(0)),
            **replicate_distribution_scores(projected, evaluation, seed)}
