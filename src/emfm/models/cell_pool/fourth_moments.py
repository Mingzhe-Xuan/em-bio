"""Optional fourth distinct-read diagnostic of within-pair RNA-share variation."""
from dataclasses import dataclass

import numpy as np

from .em import _prepare
from .moments import PairMoments, two_cell_read_moments


@dataclass(frozen=True)
class PairFourthMoments:
    lower_moments: PairMoments
    third_power_cross_moment: np.ndarray
    pair_weighted_rna_share_variance: np.ndarray


def two_cell_fourth_moments(counts, reference, pool_sizes=2, *, weights=None):
    """Population variance identity; raw empirical values have no test threshold.

    U_kkkl / M_kl - (T_kkl/M_kl)^2 is a variance under a pair-weighted
    distribution. It is zero for a fixed RNA share on each mixed-cell edge.
    Reference/occupancy/read-model errors can also produce a signal. Empirical
    ratios can be negative or undefined; no clipping or significance is applied.
    """
    data = _prepare(counts, reference, pool_sizes, weights, 50_000)
    if np.any(data.counts.sum(axis=1) < 4):
        raise ValueError("Four distinct reads per pool are required")
    lower = two_cell_read_moments(counts, reference, pool_sizes, weights=weights)
    inverse = np.linalg.pinv(data.reference)
    types = data.reference.shape[1]
    fourth = np.zeros((types, types))
    for y, weight in zip(data.counts, data.weights/data.weights.sum()):
        d = y.sum()
        s1 = inverse@y
        s2 = (inverse**2)@y
        s3 = (inverse**3)@y
        cross11 = (inverse*y)@inverse.T
        cross21 = (inverse**2*y)@inverse.T
        cross31 = (inverse**3*y)@inverse.T
        numerator = (s1[:, None]**3*s1[None, :]
                     - 3*(s1*s2)[:, None]*s1[None, :]
                     - 3*s1[:, None]**2*cross11
                     + 3*s2[:, None]*cross11
                     + 2*s3[:, None]*s1[None, :]
                     + 6*s1[:, None]*cross21-6*cross31)
        fourth += weight*numerator/(d*(d-1)*(d-2)*(d-3))
    variance = np.full((types, types), np.nan)
    for k in range(types):
        for l in range(types):
            mass = lower.second[k, l]
            if k != l and mass > 0:
                variance[k, l] = fourth[k, l]/mass-(lower.third[k, k, l]/mass)**2
    return PairFourthMoments(lower, fourth, variance)
