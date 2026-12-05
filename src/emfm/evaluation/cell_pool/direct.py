"""Independent two-gene observed likelihood and optional direct MLE control.

This is a conventional constrained optimizer, not a new statistical method.
It uses the same calibrated observation model, yield box and starts as EM.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

from emfm.models.cell_pool import DiscreteCellLoads


class PairLikelihood:
    def __init__(self, counts, reference, loads, *, weights=None, prior='unrestricted'):
        y = np.asarray(counts, dtype=float)
        phi = np.asarray(reference, dtype=float)
        if (y.ndim != 2 or y.shape[1] != 2 or not len(y) or not np.isfinite(y).all()
                or np.any(y < 0) or np.any(y != np.floor(y)) or np.any(y.sum(axis=1) < 1)):
            raise ValueError('Nonnegative integer two-gene observations required')
        if (phi.shape != (2, 2) or not np.isfinite(phi).all() or np.any(phi <= 0)
                or not np.allclose(phi.sum(axis=0), 1, atol=1e-12, rtol=0)):
            raise ValueError('Strictly positive normalized two-gene reference required')
        if not isinstance(loads, DiscreteCellLoads):
            raise ValueError('Explicit calibrated cell loads required')
        loads.validate(2)
        if prior not in ('multinomial', 'unrestricted'):
            raise ValueError('Explicit multinomial or unrestricted prior required')
        self.weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
        if (self.weights.shape != (len(y),) or not np.isfinite(self.weights).all()
                or np.any(self.weights <= 0)):
            raise ValueError('Positive finite observation weights required')
        self.prior, self.y, self.depth = prior, y[:, 0], y.sum(axis=1)
        self.phi = phi
        self.u = np.asarray(loads.relative_loads[0])[:, None]
        self.v = np.asarray(loads.relative_loads[1])[None, :]
        self.rho = np.outer(loads.probabilities[0], loads.probabilities[1]).ravel()
        self.pure_b = binom.pmf(self.y, self.depth, phi[0, 1])
        self.pure_a = binom.pmf(self.y, self.depth, phi[0, 0])

    def loglik_gradient(self, parameters):
        theta = np.asarray(parameters, dtype=float)
        expected = 3 if self.prior == 'unrestricted' else 2
        if theta.shape != (expected,) or not np.isfinite(theta).all():
            raise ValueError('Finite parameters with correct dimension required')
        alpha = theta[-1]
        r = (np.exp(alpha)*self.u/(np.exp(alpha)*self.u+self.v)).ravel()
        contrast = self.phi[0, 0]-self.phi[0, 1]
        q = self.phi[0, 1]+contrast*r
        f = binom.pmf(self.y[:, None], self.depth[:, None], q[None, :])
        mixed = f@self.rho
        derivative = (f*(self.y[:, None]-self.depth[:, None]*q)
                      /(q*(1-q))*(contrast*r*(1-r)))@self.rho
        if self.prior == 'unrestricted':
            omega = np.r_[theta[:2], 1-theta[:2].sum()]
            # SLSQP may make tiny infeasible intermediate evaluations; the
            # final fit is explicitly checked, rather than clipping parameters.
            columns = (self.pure_b-self.pure_a, mixed-self.pure_a, omega[1]*derivative)
        else:
            p = theta[0]
            omega = np.array([(1-p)**2, 2*p*(1-p), p*p])
            columns = (-2*(1-p)*self.pure_b+2*(1-2*p)*mixed+2*p*self.pure_a,
                       omega[1]*derivative)
        probability = omega[0]*self.pure_b+omega[1]*mixed+omega[2]*self.pure_a
        if np.any(probability <= 0):
            return -np.inf, np.zeros(expected)
        gradient = np.column_stack(columns).T@(self.weights/probability)
        return float(self.weights@np.log(probability)), gradient


def fit_direct_pairs(counts, reference, loads, *, weights=None, prior='unrestricted',
                     initial_p=.5, initial_log_yield=0., initial_omega=None,
                     log_yield_bound=12., max_iterations=1000, tolerance=1e-12):
    """SLSQP on the *observed* likelihood; no latent labels or query data."""
    likelihood = PairLikelihood(counts, reference, loads, weights=weights, prior=prior)
    if (not np.isfinite(log_yield_bound) or not 0 < log_yield_bound <= 100
            or not np.isfinite(initial_log_yield) or abs(initial_log_yield) > log_yield_bound
            or not 0 <= initial_p <= 1 or type(max_iterations) is not int or max_iterations < 1
            or not 0 < tolerance < 1):
        raise ValueError('Valid start, numerical box and optimization budget required')
    if prior == 'unrestricted':
        omega = (np.array([(1-initial_p)**2, 2*initial_p*(1-initial_p), initial_p**2])
                 if initial_omega is None else np.asarray(initial_omega, dtype=float))
        if (omega.shape != (3,) or not np.isfinite(omega).all() or np.any(omega < 0)
                or not np.isclose(omega.sum(), 1, atol=1e-12, rtol=0)):
            raise ValueError('Initial count-law simplex required')
        start = np.r_[omega[:2], initial_log_yield]
        constraints = [{'type': 'ineq', 'fun': lambda x: 1-x[0]-x[1],
                        'jac': lambda x: np.array([-1., -1., 0.])}]
        bounds = [(0., 1.), (0., 1.), (-log_yield_bound, log_yield_bound)]
    else:
        if initial_omega is not None:
            raise ValueError('IID count prior cannot use a free omega start')
        start = np.array([initial_p, initial_log_yield])
        constraints = []
        bounds = [(0., 1.), (-log_yield_bound, log_yield_bound)]
    initial_ll = likelihood.loglik_gradient(start)[0]
    def objective(x):
        ll, gradient = likelihood.loglik_gradient(x)
        return -ll/likelihood.weights.sum(), -gradient/likelihood.weights.sum()
    fit = minimize(objective, start, jac=True, method='SLSQP', bounds=bounds,
                   constraints=constraints, options={'ftol': tolerance, 'maxiter': max_iterations})
    if prior == 'unrestricted':
        omega = np.r_[fit.x[:2], 1-fit.x[:2].sum()]
        p = omega[2]+omega[1]/2
    else:
        p = fit.x[0]
        omega = np.array([(1-p)**2, 2*p*(1-p), p*p])
    feasible = bool(np.isfinite(fit.x).all() and np.min(omega) >= 0 and np.max(omega) <= 1
                    and abs(fit.x[-1]) <= log_yield_bound)
    final_ll = likelihood.loglik_gradient(fit.x)[0]
    feasible = feasible and bool(np.isfinite(final_ll))
    return {'cell_fractions': [float(p), float(1-p)],
            'relative_rna_yields': [float(np.exp(fit.x[-1])), 1.],
            'count_probabilities': omega.tolist(), 'prior': prior,
            'log_likelihood': float(final_ll) if np.isfinite(final_ll) else None,
            'initial_log_likelihood': initial_ll, 'iterations': int(fit.nit),
            'converged': bool(fit.success and feasible), 'feasible': feasible,
            'optimizer_status': int(fit.status), 'optimizer_message': str(fit.message),
            'yield_on_numerical_bound': bool(abs(fit.x[-1]) >= log_yield_bound-1e-6),
            'function_evaluations': int(fit.nfev)}
