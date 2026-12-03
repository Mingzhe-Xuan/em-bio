import numpy as np
from scipy.stats import wasserstein_distance


def _samples(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (observed.ndim != 2 or predicted.ndim != 2 or observed.shape[1] != predicted.shape[1]
            or len(observed) == 0 or len(predicted) == 0):
        raise ValueError("Distribution samples must have matching feature dimensions")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("Distribution samples must be finite")
    return observed, predicted


def sliced_wasserstein(observed, predicted, projections=64, seed=0):
    observed, predicted = _samples(observed, predicted)
    directions = np.random.default_rng(seed).normal(size=(observed.shape[1], projections))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    left, right = observed @ directions, predicted @ directions
    return float(np.mean([wasserstein_distance(left[:, i], right[:, i])
                          for i in range(projections)]))


def centered_sliced_wasserstein(observed, predicted, projections=64, seed=0):
    """Translation-invariant shape diagnostic; not an adjusted prediction."""
    observed, predicted = _samples(observed, predicted)
    return sliced_wasserstein(observed - observed.mean(axis=0),
                              predicted - predicted.mean(axis=0), projections, seed)


def rmse(observed, predicted):
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    if observed.shape != predicted.shape:
        raise ValueError("RMSE arrays must have the same shape")
    return float(np.sqrt(np.mean((observed - predicted)**2)))
