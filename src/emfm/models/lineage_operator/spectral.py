import math
import numpy as np
from scipy.linalg import expm, logm
from .settings import OperatorSettings
from .statistics import clone_pair_matrices


def fit_pair_operator(G, H, delta, *, settings=None):
    """Conditional two-state fit with explicit failures and no regularization.

    With the stated observation assumptions, H G^-1 = alpha exp(A delta).
    The trace-free log is physical only for known unbiased state capture.
    Numerical tolerances do not establish statistical identification or confidence.
    """
    settings = (settings or OperatorSettings()).validate()
    if isinstance(delta, bool) or not math.isfinite(delta) or delta <= 0:
        raise ValueError('delta must be finite and positive')
    G, H = np.asarray(G, dtype=float), np.asarray(H, dtype=float)
    if G.shape != (2, 2) or H.shape != (2, 2) or not np.all(np.isfinite(G)) or not np.all(np.isfinite(H)):
        raise ValueError('Finite 2 by 2 pair matrices required')
    result = {'status': 'not_fitted', 'settings': settings.to_dict(), 'delta': float(delta),
              'G': G.tolist(), 'H': H.tolist(), 'spectral_gap': None,
              'trace_free_physical_generator': None,
              'absolute_common_growth_identified': False,
              'statistical_uncertainty_established': False}
    identity_applicable = settings.self_pair_correction and settings.clone_selection == 'all_observed_union'
    result['sampling_identity_applicable_if_assumptions_hold'] = identity_applicable
    def fail(status):
        result['status'] = status
        return result
    singular = np.linalg.svd(G, compute_uv=False)
    result['G_singular_values'] = singular.tolist()
    if singular[0] == 0 or singular[-1] <= settings.rank_tolerance*singular[0]:
        return fail('rank_deficient_early_pairs')
    condition = float(singular[0]/singular[-1]); result['G_condition'] = condition
    if condition > settings.condition_limit:
        return fail('ill_conditioned_early_pairs')
    try:
        B = np.linalg.solve(G.T, H.T).T
    except np.linalg.LinAlgError:
        return fail('linear_solve_failure')
    if not np.all(np.isfinite(B)):
        return fail('nonfinite_operator')
    result['observable_operator'] = B.tolist()
    eigenvalues = np.linalg.eigvals(B)
    result['eigenvalues'] = [{'real': float(x.real), 'imag': float(x.imag)} for x in eigenvalues]
    tol = settings.numerical_tolerance
    if np.max(np.abs(eigenvalues.imag)) > tol*max(1., float(np.max(np.abs(eigenvalues)))):
        return fail('complex_spectrum')
    values = eigenvalues.real
    if np.any(values <= 0):
        return fail('nonpositive_spectrum')
    result['spectral_gap_candidate'] = float((np.log(values.max())-np.log(values.min()))/delta)
    if np.min(B) < -tol*max(1., float(np.max(np.abs(B)))):
        return fail('negative_operator_entry')
    try:
        L = logm(B)/delta
    except (ValueError, np.linalg.LinAlgError):
        return fail('matrix_log_failure')
    if not np.all(np.isfinite(L)):
        return fail('nonfinite_log')
    if np.max(np.abs(L.imag)) > tol*max(1., float(np.max(np.abs(L)))):
        return fail('complex_matrix_log')
    L = L.real
    result['raw_observed_log'] = L.tolist()
    residual = float(np.linalg.norm(expm(delta*L)-B)/max(np.linalg.norm(B), np.finfo(float).tiny))
    result['log_reconstruction_relative_error'] = residual
    if residual > tol*10:
        return fail('inaccurate_matrix_log')
    if min(L[0, 1], L[1, 0]) < -tol*max(1., float(np.max(np.abs(L)))):
        return fail('nonmetzler_log')
    centered = L-np.trace(L)*np.eye(2)/2
    result['trace_free_observed_log'] = centered.tolist()
    result['spectral_gap'] = result['spectral_gap_candidate']
    result['relative_memory_time'] = (1/result['spectral_gap']) if result['spectral_gap'] > 0 else None
    if settings.capture_model == 'arbitrary_time_scalar' and identity_applicable:
        result['trace_free_physical_generator'] = centered.tolist()
    result['status'] = 'ok_conditional'
    return result


def fit_clone_operator(early, late, delta, *, settings=None):
    settings = (settings or OperatorSettings()).validate()
    pairs = clone_pair_matrices(early, late, settings=settings)
    result = fit_pair_operator(pairs['G'], pairs['H'], delta, settings=settings)
    result['count_summary'] = {k: v for k, v in pairs.items() if k not in ('G', 'H')}
    return result
