"""Observable within-clone distinct-cell moments; no zero catalog needed."""
import numpy as np


def clone_factorial_moments(counts):
    """Counts are clone x state, including singletons and optional zero clones.

    The returned tensor divides a distinct-cell pair sum by the cell sum.
    Finite ratios can be noisy; state assignments must already be known.
    """
    n = np.asarray(counts, dtype=float)
    if (n.ndim != 2 or not all(n.shape) or not np.isfinite(n).all()
            or np.any(n < 0) or np.any(n != np.floor(n))):
        raise ValueError('Finite nonnegative integer clone-by-state counts required')
    total = n.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('At least one observed cell required')
    tensor = (n.T@n-np.diag(n.sum(axis=0)))/total
    if not np.isfinite(tensor).all():
        raise ValueError('Finite factorial moments required')
    result = {'total_observed_cells': int(total), 'positive_clones': int(np.count_nonzero(n.sum(axis=1))),
              'type_fractions': (n.sum(axis=0)/total).tolist(), 'factorial_tensor': tensor.tolist(),
              'total_mode': float(tensor.sum()/2)}
    if n.shape[1] == 2:
        contrast = np.array([1., -1.])
        result['contrast_mode'] = float(contrast@tensor@contrast/2)
    return result
