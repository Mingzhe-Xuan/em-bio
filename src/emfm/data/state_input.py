"""Explicit count representation for the pinned native SE inference interface."""

import numpy as np
from scipy import sparse


def prepare_native_state_counts(counts, representation='log1p'):
    """Use the documented log-count path without library-size normalization.

    Thresholds follow the pinned official collator. Raw ambiguity is a format
    diagnostic, not a model error rate or a learned biological label.
    """
    if representation not in ('raw', 'log1p'):
        raise ValueError('Explicit raw/log1p count representation required')
    raw = sparse.csr_matrix(counts, dtype=np.float32, copy=True)
    raw.sum_duplicates(); raw.eliminate_zeros()
    if (not len(raw.data) or not np.isfinite(raw.data).all() or np.any(raw.data < 0)
            or np.any(raw.data != np.rint(raw.data))):
        raise ValueError('Finite nonnegative integer source counts required')
    libraries = np.asarray(raw.sum(axis=1, dtype=np.float64)).ravel()
    if np.any(libraries <= 0):
        raise ValueError('Positive source libraries required')
    maxima = np.asarray(raw.max(axis=1).toarray()).ravel()
    candidates = np.flatnonzero(maxima <= 35)
    ambiguous = np.zeros(raw.shape[0], dtype=bool)
    if len(candidates):
        probe = raw[candidates].copy()
        probe.data = np.expm1(probe.data)
        totals = np.asarray(probe.sum(axis=1, dtype=np.float64)).ravel()
        ambiguous[candidates] = np.trunc(totals) <= 5_000_000
    diagnostics = {'representation': representation, 'library_normalization_applied': False,
                   'source_cells': raw.shape[0], 'raw_heuristic_ambiguous_cells': int(ambiguous.sum()),
                   'maximum_source_library': float(libraries.max()),
                   'raw_ambiguity_scope': 'Numerical published-rule diagnostic before native encoding; not prediction accuracy'}
    if representation == 'raw':
        return raw, diagnostics
    result = raw.copy(); result.data = np.log1p(result.data)
    reconstructed = result.copy(); reconstructed.data = np.expm1(reconstructed.data)
    recovered = np.asarray(reconstructed.sum(axis=1, dtype=np.float64)).ravel()
    if result.data.max() > 35 or recovered.max() >= 5_000_000:
        raise ValueError('Log-count input exceeds the native unambiguous log-branch contract')
    diagnostics['native_log_branch_supported'] = True
    return result, diagnostics
