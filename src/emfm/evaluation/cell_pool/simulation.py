"""Explicit generative truth, kept separate from the fitting interface."""
from dataclasses import dataclass

import numpy as np

from emfm.models.cell_pool import DiscreteCellLoads


@dataclass(frozen=True)
class SampledPools:
    counts: np.ndarray
    type_counts: np.ndarray
    cell_types: np.ndarray
    cell_rna_loads: np.ndarray


def sample_pairs(rng, number, depth, reference, mean_yields, count_probabilities, loads):
    """Draw genuinely finite independent two-cell pools, then library reads.

    Coarse count order is (0,2), (1,1), (2,0). No library selection or missing
    occupancy is simulated. Calibrated load laws are independent between cells.
    """
    phi = np.asarray(reference, dtype=float)
    a = np.asarray(mean_yields, dtype=float)
    omega = np.asarray(count_probabilities, dtype=float)
    if not isinstance(rng, np.random.Generator):
        raise ValueError('Explicit numpy Generator required')
    if type(number) is not int or number < 1 or type(depth) is not int or depth < 1:
        raise ValueError('Positive integer pool number and depth required')
    if (phi.ndim != 2 or phi.shape[1] != 2 or not np.isfinite(phi).all()
            or np.any(phi < 0) or not np.allclose(phi.sum(axis=0), 1, atol=1e-12, rtol=0)):
        raise ValueError('Two normalized nonnegative reference columns required')
    if a.shape != (2,) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('Two positive mean RNA yields required')
    if (omega.shape != (3,) or not np.isfinite(omega).all() or np.any(omega < 0)
            or not np.isclose(omega.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError('Explicit three-state count probability simplex required')
    if not isinstance(loads, DiscreteCellLoads):
        raise ValueError('Explicit cell-load distribution required')
    loads.validate(2)
    n_a = rng.choice(3, size=number, p=omega)
    type_counts = np.c_[n_a, 2-n_a]
    cell_types = np.column_stack((np.where(n_a > 0, 0, 1), np.where(n_a == 2, 0, 1)))
    cell_rna = np.empty((number, 2))
    counts = np.empty((number, phi.shape[0]), dtype=np.int64)
    for b in range(number):
        for j, k in enumerate(cell_types[b]):
            cell_rna[b, j] = a[k]*rng.choice(loads.relative_loads[k], p=loads.probabilities[k])
        q = phi[:, cell_types[b]]@cell_rna[b]/cell_rna[b].sum()
        counts[b] = rng.multinomial(depth, q)
    return SampledPools(counts, type_counts, cell_types, cell_rna)


def repeated_row_weights(counts, *, compress):
    """Lossless duplicate-row compression for a common pool size and reference."""
    values = np.asarray(counts)
    if type(compress) is not bool:
        raise ValueError('Explicit boolean compression choice required')
    if values.ndim != 2 or not len(values):
        raise ValueError('Nonempty count matrix required')
    if compress:
        unique, weights = np.unique(values, axis=0, return_counts=True)
        return unique, weights.astype(float)
    return values.copy(), np.ones(len(values))
