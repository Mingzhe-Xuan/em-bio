import numpy as np
from .settings import OperatorSettings


def _counts(value):
    result = np.asarray(value, dtype=float)
    if result.ndim != 2 or result.shape[1] != 2:
        raise ValueError('Known two-state counts must have shape (clones, 2)')
    if not np.all(np.isfinite(result)) or np.any(result < 0) or np.any(result != np.floor(result)):
        raise ValueError('Counts must be finite nonnegative integers')
    if np.any(result > 2**26):
        raise ValueError('Counts exceed the bounded float64 pair-count implementation')
    return result


def clone_pair_matrices(early, late, *, settings=None):
    """Aligned clone UNION required; zero rows and global singletons contribute zero.

    Returned arrays are sums, not centered covariances or per-clone normalizations.
    The factorial Gram can be indefinite; no positive-definite projection is used.
    """
    settings = (settings or OperatorSettings()).validate()
    early, late = _counts(early), _counts(late)
    if early.shape != late.shape:
        raise ValueError('Early/late clone rows must be aligned with identical shapes')
    retained = np.ones(len(early), dtype=bool)
    if settings.clone_selection == 'observed_at_both_times':
        retained = (early.sum(axis=1) > 0) & (late.sum(axis=1) > 0)
    first, last = early[retained], late[retained]
    G = first.T @ first
    if settings.self_pair_correction:
        G = G - np.diag(first.sum(axis=0))
    H = last.T @ first
    return {
        'G': G, 'H': H,
        'input_clones': len(early), 'retained_rows': int(retained.sum()),
        'positive_union': int(np.count_nonzero(early.sum(axis=1)+late.sum(axis=1))),
        'global_observed_singletons': int(np.count_nonzero(early.sum(axis=1)+late.sum(axis=1) == 1)),
        'early_cells': int(first.sum()), 'late_cells': int(last.sum()),
    }
