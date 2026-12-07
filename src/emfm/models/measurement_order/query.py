"""Optional simplex likelihood fit; nonconvex residuals are not global bounds."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def query_loss_gradient(model, theta, counts, eta, beta):
    y = np.asarray(counts, float)
    theta = np.asarray(theta, float)
    if not np.isfinite(theta).all() or np.any(theta < 0) or theta.sum() <= 0:
        raise ValueError('Positive-total nonnegative optimizer coordinates required')
    # The normalized power model is homogeneous of degree zero in theta.
    # This exact extension accommodates off-equality SLSQP probes while the
    # public physical-composition validator and final feasibility stay strict.
    log_p, _, _ = model.components(theta/theta.sum(), eta, beta)
    u = (model.log_reference + eta) / beta
    log_theta = np.full_like(theta, -np.inf)
    np.log(theta, out=log_theta, where=theta > 0)
    total = logsumexp(u + log_theta, axis=1)
    derivative = beta*np.exp(u-total[:, None])
    relative = y/y.sum()
    return -float(relative @ log_p), derivative.T @ (np.exp(log_p)-relative)


def fit_query(model, counts, calibration, *, max_iter=1000, tolerance=1e-12, kkt_tolerance=1e-7):
    start = perf_counter()
    if not calibration.qualified:
        return {'qualified': False, 'reason': 'calibration_ineligible', 'trials': [], 'seconds': 0.}
    y = np.asarray(counts, float)
    if y.shape != (model.reference.shape[0],) or not np.isfinite(y).all() or np.any(y < 0) or y.sum() <= 0:
        raise ValueError('Actual nonnegative aligned query with positive total required')
    k = model.n_types
    starts = [np.ones(k)/k]
    for j in range(k):
        initial = np.full(k, .49/(k-1)); initial[j] = .51; starts.append(initial)
    trials = []
    for initial in starts:
        result = minimize(lambda t: query_loss_gradient(model, t, y, calibration.eta, calibration.beta),
                          initial, method='SLSQP', jac=True, bounds=[(0., 1.)]*k,
                          constraints=[{'type': 'eq', 'fun': lambda t: t.sum()-1,
                                        'jac': lambda t: np.ones_like(t)}],
                          options={'maxiter': max_iter, 'ftol': tolerance})
        feasible = bool(np.isfinite(result.x).all() and np.min(result.x) >= -1e-8 and abs(result.x.sum()-1) <= 1e-8)
        theta = np.maximum(result.x, 0.) if feasible else None
        if feasible:
            theta /= theta.sum()
            value, gradient = query_loss_gradient(model, theta, y, calibration.eta, calibration.beta)
            residual = max(0., float(gradient @ theta-gradient.min()))
        else:
            value, residual = None, None
        qualified = bool(feasible and np.isfinite(value) and residual <= kkt_tolerance)
        trials.append({'theta': theta.tolist() if feasible else None, 'NLL_per_RNA': value,
                       'simplex_first_order_residual': residual, 'qualified': qualified,
                       'optimizer_success': bool(result.success), 'iterations': int(result.nit),
                       'message': str(result.message)})
    eligible = [t for t in trials if t['qualified']]
    chosen = min(eligible, key=lambda t: t['NLL_per_RNA']) if eligible else None
    return {'qualified': bool(eligible), 'theta': chosen['theta'] if chosen else None,
            'NLL_per_RNA': chosen['NLL_per_RNA'] if chosen else None, 'trials': trials,
            'seconds': perf_counter()-start,
            'residual_scope': 'Simplex first-order stationarity only; no global bound for nonlinear family'}
