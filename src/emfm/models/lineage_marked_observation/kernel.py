"""Geometric total counts, multinomial marks and known unequal retention.

This is an observation kernel, not a fitted predictor or a biological rate
estimator. The source cohort is selected by total early count >= minimum.
"""
import numpy as np
from scipy.special import gammaln, logsumexp, xlogy


def _parameters(b, alpha, keep):
    b, alpha, keep = np.asarray(b, float), np.asarray(alpha, float), np.asarray(keep, float)
    if (b.ndim != 1 or not len(b) or alpha.ndim != 2 or alpha.shape[0] != len(b)
            or not np.isfinite(b).all() or np.any((b <= 0) | (b >= 1))
            or not np.isfinite(alpha).all() or np.any(alpha <= 0)
            or not np.allclose(alpha.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError('Interior geometric shapes and positive normalized mark probabilities required')
    if keep.ndim == 1:
        keep = keep[None, :]
    if (keep.ndim != 2 or keep.shape[1] != alpha.shape[1] or not np.isfinite(keep).all()
            or np.any((keep < 0) | (keep > 1)) or np.any(keep.sum(axis=1) == 0)):
        raise ValueError('Known mark retention vectors in [0,1] with positive total required')
    retained = keep @ alpha.T
    denominator = 1 - b[None, :] * (1 - retained)
    return b, alpha, keep, retained, denominator


def _minimum(minimum):
    if type(minimum) is not int or minimum < 1:
        raise ValueError('Positive source early-only count threshold required')


def _observations(counts, alpha, keep, minimum):
    _minimum(minimum)
    counts = np.asarray(counts)
    if (counts.ndim != 2 or not len(counts) or counts.shape[1] != alpha.shape[1]
            or not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts))
            or np.any(counts > 2**26) or np.any(counts.sum(axis=1) < minimum)):
        raise ValueError('Aligned retained integer mark counts with early-only enrollment required')
    if keep.shape[0] not in (1, len(counts)):
        raise ValueError('One retention vector or one per observation required')
    keep = np.broadcast_to(keep, counts.shape)
    if np.any((counts > 0) & (keep == 0)):
        raise ValueError('Observed mark is impossible under zero retention; no probability floor')
    return counts.astype(np.int64), keep


def log_observation_mass(counts, b, alpha, keep, *, minimum=2):
    """Return [observation,component] masses before target-cohort normalization."""
    b, alpha, keep, _, denominator = _parameters(b, alpha, keep)
    counts, keep = _observations(counts, alpha, keep, minimum)
    total = counts.sum(axis=1)
    coefficient = gammaln(total + 1) - gammaln(counts + 1).sum(axis=1)
    marks = xlogy(counts[:, None, :], alpha[None, :, :] * keep[:, None, :]).sum(axis=2)
    return (np.log1p(-b)[None, :] + (total[:, None] - minimum) * np.log(b)[None, :]
            - (total[:, None] + 1) * np.log(denominator) + coefficient[:, None] + marks)


def passing_mass(b, alpha, keep, *, minimum=2):
    """Each component's probability of still passing the target count filter."""
    _minimum(minimum)
    _, _, _, retained, denominator = _parameters(b, alpha, keep)
    return (retained / denominator)**minimum


def component_posterior(counts, weights, b, alpha, keep, *, minimum=2):
    weights = np.asarray(weights, float)
    if (weights.shape != np.asarray(b).shape or not np.isfinite(weights).all() or np.any(weights <= 0)
            or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12)):
        raise ValueError('Positive normalized source-cohort component weights required')
    value = log_observation_mass(counts, b, alpha, keep, minimum=minimum) + np.log(weights)[None, :]
    return np.exp(value - logsumexp(value, axis=1)[:, None])


def lost_mark_means(counts, b, alpha, keep, *, minimum=2):
    """E[lost source mark counts | retained counts, component], shape [n,K,D]."""
    b, alpha, keep, _, denominator = _parameters(b, alpha, keep)
    counts, keep = _observations(counts, alpha, keep, minimum)
    return ((counts.sum(axis=1)[:, None, None] + 1) * b[None, :, None]
            * alpha[None, :, :] * (1 - keep[:, None, :]) / denominator[:, :, None])
