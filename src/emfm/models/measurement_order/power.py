"""A phenomenological power response; no claim of a specific UMI mechanism."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, xlogy


@dataclass
class PowerFit:
    eta: np.ndarray
    beta: float
    qualified: bool
    trials: list
    seconds: float


class PowerObservation:
    """p_g proportional to [sum_k theta_k (R_gk exp eta_k)^(1/beta)]^beta.

    R columns are positive, normalized observed pure-source profiles. eta[-1]=0
    fixes an unobservable common type scale. beta=1 is the linear yield model.
    Pure samples cannot identify eta or beta. Neither a physical UMI capacity
    nor arbitrary gene-specific assay responses can be inferred from this model.
    """

    def __init__(self, reference):
        r = np.asarray(reference, dtype=float)
        if (r.ndim != 2 or r.shape[1] < 2 or not np.isfinite(r).all()
                or np.any(r <= 0) or not np.allclose(r.sum(axis=0), 1, atol=1e-12, rtol=0)):
            raise ValueError('Positive normalized original source profiles required')
        self.reference = r.copy()
        self.log_reference = np.log(r)
        self.n_types = r.shape[1]

    def components(self, theta, eta, beta):
        theta, eta = np.asarray(theta, float), np.asarray(eta, float)
        if (theta.shape != (self.n_types,) or eta.shape != theta.shape
                or not np.isfinite(theta).all() or not np.isfinite(eta).all()
                or np.any(theta < 0) or not np.isclose(theta.sum(), 1, atol=1e-12, rtol=0)
                or not np.isfinite(beta) or beta <= 0):
            raise ValueError('Finite simplex composition, type scales and positive beta required')
        log_theta = np.full_like(theta, -np.inf)
        np.log(theta, out=log_theta, where=theta > 0)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            u = (self.log_reference + eta) / beta
            total = logsumexp(u + log_theta, axis=1)
            zeta = np.exp(u + log_theta - total[:, None])
            ell = beta * total
            log_p = ell - logsumexp(ell)
        # d ell / d beta = -KL(zeta_g || theta). Restrict to supported theta.
        active = theta > 0
        entropy_score = -np.sum(xlogy(zeta[:, active], zeta[:, active])
                                - zeta[:, active] * log_theta[active], axis=1)
        return log_p, zeta, entropy_score

    def loss_gradient(self, x, counts, labels, *, nonlinear):
        x, y, theta = np.asarray(x, float), np.asarray(counts, float), np.asarray(labels, float)
        dim = self.n_types - 1
        if (x.shape != (dim + int(nonlinear),) or y.ndim != 2
                or y.shape[1] != self.reference.shape[0] or theta.shape != (len(y), self.n_types)
                or not np.isfinite(y).all() or np.any(y < 0) or np.any(y.sum(axis=1) <= 0)):
            raise ValueError('Actual aligned calibration libraries and known compositions required')
        eta = np.r_[x[:dim], 0.]
        try:
            with np.errstate(over='raise', invalid='raise', under='ignore'):
                beta = float(np.exp(x[-1])) if nonlinear else 1.
            if beta <= 0 or not np.isfinite(beta):
                return np.inf, np.full_like(x, np.nan)
            loss, grad = 0., np.zeros_like(x)
            total_count = float(y.sum())
            for row, composition in zip(y, theta):
                log_p, zeta, entropy_score = self.components(composition, eta, beta)
                residual = row.sum() * np.exp(log_p) - row
                loss -= float(row @ log_p) / total_count
                grad[:dim] += zeta[:, :dim].T @ residual / total_count
                if nonlinear:
                    grad[-1] += float(residual @ entropy_score) * beta / total_count
            return loss, grad
        except (FloatingPointError, OverflowError):
            return np.inf, np.full_like(x, np.nan)

    def fit(self, counts, labels, *, nonlinear, max_iter=2000, tolerance=1e-7):
        import time
        started = time.perf_counter()
        dim = self.n_types - 1
        y, labels = np.asarray(counts, float), np.asarray(labels, float)
        # Sufficient statistics for identical known compositions are exact;
        # validation still retains each original physical well separately.
        distinct, inverse = np.unique(labels, axis=0, return_inverse=True)
        pooled = np.zeros((len(distinct), y.shape[1]))
        np.add.at(pooled, inverse, y)
        starts = [np.zeros(dim)] if not nonlinear else [np.r_[np.zeros(dim), np.log(b)] for b in (1., .5, 2.)]
        trials, fits = [], []
        for initial in starts:
            result = minimize(lambda x: self.loss_gradient(x, pooled, distinct, nonlinear=nonlinear),
                              initial, jac=True, method='BFGS',
                              options={'maxiter': max_iter, 'gtol': tolerance * .1})
            value, gradient = self.loss_gradient(result.x, pooled, distinct, nonlinear=nonlinear)
            with np.errstate(over='ignore', under='ignore'):
                beta = float(np.exp(result.x[-1])) if nonlinear else 1.
            norm = float(np.max(np.abs(gradient)))
            qualified = bool(np.isfinite(value) and np.isfinite(result.x).all()
                             and np.isfinite(beta) and beta > 0 and norm <= tolerance)
            trials.append({'initial': initial.tolist(), 'parameters': result.x.tolist(),
                           'NLL_per_RNA': float(value), 'gradient_max_abs': norm,
                           'qualified': qualified, 'optimizer_success': bool(result.success),
                           'message': str(result.message), 'iterations': int(result.nit), 'beta': beta})
            fits.append((value, result.x.copy(), beta, qualified))
        eligible = [f for f in fits if f[-1]]
        chosen = min(eligible or fits, key=lambda v: v[0] if np.isfinite(v[0]) else np.inf)
        return PowerFit(np.r_[chosen[1][:dim], 0.], chosen[2], bool(eligible), trials,
                        time.perf_counter() - started)

    def predict(self, fit, counts, labels):
        y, labels = np.asarray(counts, float), np.asarray(labels, float)
        if not fit.qualified:
            return {'qualified': False, 'reason': 'calibration_not_stationary'}
        nll = [-float(row @ self.components(t, fit.eta, fit.beta)[0]) / row.sum()
               for row, t in zip(y, labels)]
        return {'qualified': True, 'equal_well_NLL': float(np.mean(nll)),
                'RNA_weighted_NLL': float(np.average(nll, weights=y.sum(axis=1))),
                'per_well_NLL': nll, 'wells': len(nll)}

    def information(self, theta, eta, beta, *, relative_tolerance=1e-8):
        """Expected information for log(beta) after projecting type-yield scores.

        This is local and conditional on R, at a specified known composition.
        It is not a confidence interval or identification under arbitrary bias.
        """
        log_p, zeta, entropy_score = self.components(theta, eta, beta)
        p = np.exp(log_p)
        nuisance = zeta[:, :-1]
        nuisance -= p @ nuisance
        score = beta * entropy_score
        score -= p @ score
        weighted = np.sqrt(p)[:, None] * nuisance
        target = np.sqrt(p) * score
        coef, _, rank, singular = np.linalg.lstsq(weighted, target, rcond=relative_tolerance)
        residual = target - weighted @ coef
        information = float(residual @ residual)
        return {'conditional_log_beta_information_per_RNA': information,
                'nuisance_rank': int(rank), 'expected_nuisance_rank': self.n_types - 1,
                'nuisance_singular_values': singular.tolist(),
                'locally_informative': bool(rank == self.n_types - 1 and information > 1e-12),
                'scope': 'Local expected information, fixed pure reference, specified known mixture'}
