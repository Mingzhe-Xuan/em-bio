"""Known-reference multinomial unmixing; weights represent measurable read shares."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize


def _objective_gradient(weights, relative_counts, profiles):
    probabilities = profiles @ weights
    return (-float(relative_counts @ np.log(probabilities)),
            -(profiles.T @ (relative_counts / probabilities)))


def fit_count_mixture(counts, profiles, *, solver='em', initial=None, max_iter=1000, tol=1e-9):
    """Fit one sample against a fixed, positive, column-normalized reference.

    Smoothing/selection of reference genes belongs to the training protocol.
    The returned likelihood omits the parameter-independent multinomial factor.
    """
    started = perf_counter()
    counts, profiles = np.asarray(counts, dtype=float), np.asarray(profiles, dtype=float)
    if (counts.ndim != 1 or profiles.ndim != 2 or profiles.shape[0] != counts.size
            or profiles.shape[1] < 1 or counts.size < 1
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or not np.isfinite(counts.sum()) or counts.sum() <= 0
            or not np.isfinite(profiles).all() or np.any(profiles <= 0)
            or not np.allclose(profiles.sum(axis=0), 1, rtol=0, atol=1e-10)):
        raise ValueError('Positive count total and finite positive column-normalized profiles required')
    if solver not in ('em', 'slsqp') or not isinstance(max_iter, int) or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('Explicit supported solver, positive iteration budget and tolerance required')
    k = profiles.shape[1]
    weights = np.full(k, 1 / k) if initial is None else np.asarray(initial, dtype=float).copy()
    if (weights.shape != (k,) or not np.isfinite(weights).all() or np.any(weights <= 0)
            or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10)):
        raise ValueError('Strictly positive simplex initialization required')
    relative = counts / counts.sum()
    objective = _objective_gradient(weights, relative, profiles)[0]
    history, converged = [objective], False
    if solver == 'em':
        for iteration in range(1, max_iter + 1):
            allocation_sums = weights * (profiles.T @ (relative / (profiles @ weights)))
            updated = allocation_sums / allocation_sums.sum()
            current = _objective_gradient(updated, relative, profiles)[0]
            if current > history[-1] + 1e-10:
                raise FloatingPointError('Multinomial EM objective increased')
            history.append(current)
            change = np.max(np.abs(updated - weights)); weights = updated
            if change <= tol:
                converged = True
                break
        message = 'weight change tolerance reached' if converged else 'iteration budget exhausted'
    else:
        result = minimize(_objective_gradient, weights, args=(relative, profiles), jac=True,
                          method='SLSQP', bounds=[(0, 1)] * k,
                          constraints=[{'type':'eq', 'fun':lambda w:w.sum()-1,
                                        'jac':lambda w:np.ones_like(w)}],
                          options={'maxiter':max_iter, 'ftol':tol})
        if (not np.isfinite(result.x).all() or np.min(result.x) < -1e-8
                or abs(result.x.sum() - 1) > 1e-8):
            raise FloatingPointError('Direct solver returned infeasible mixture weights')
        weights = np.maximum(result.x, 0); weights /= weights.sum()
        history.append(_objective_gradient(weights, relative, profiles)[0])
        iteration, converged, message = int(result.nit), bool(result.success), str(result.message)
    return {'weights':weights, 'solver':solver, 'iterations':iteration, 'converged':converged,
            'message':message, 'objective_history_per_read':history,
            'objective_history_scope':'all EM iterations' if solver=='em' else 'initial/final direct objective',
            'count_total':float(counts.sum()), 'seconds':perf_counter()-started,
            'target':'measurable read contribution; RNA mass or cell fraction requires external calibration'}


def rna_fractions_from_read_weights(weights, source_yields):
    """Convert using supplied positive per-source read yield per unit RNA mass."""
    weights, yields = np.asarray(weights, dtype=float), np.asarray(source_yields, dtype=float)
    if (weights.ndim < 1 or yields.ndim != 1 or yields.size < 1 or weights.shape[-1] != yields.size
            or not np.isfinite(weights).all() or not np.isfinite(yields).all()
            or np.any(weights < 0) or np.any(weights.sum(axis=-1) <= 0) or np.any(yields <= 0)):
        raise ValueError('Nonnegative nonempty weights and positive source RNA yields required')
    mass = weights / yields
    if (not np.isfinite(mass).all() or not np.isfinite(mass.sum(axis=-1)).all()
            or np.any(mass.sum(axis=-1) <= 0)):
        raise ValueError('Finite RNA mass conversion required')
    return mass / mass.sum(axis=-1, keepdims=True)
