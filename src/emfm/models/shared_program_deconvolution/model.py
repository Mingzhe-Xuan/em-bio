"""A common sample response couples type-specific expression changes."""
import numpy as np
from scipy.special import logsumexp


class ProgramReference:
    def __init__(self, baseline, stimulated, *, family='log_linear'):
        baseline, stimulated = np.asarray(baseline, float), np.asarray(stimulated, float)
        if (baseline.ndim != 2 or min(baseline.shape) < 1 or baseline.shape != stimulated.shape
                or any(not np.isfinite(v).all() or np.any(v <= 0) or not np.allclose(v.sum(axis=0), 1., rtol=0, atol=1e-10)
                       for v in (baseline, stimulated))):
            raise ValueError('Aligned positive column-normalized paired references required')
        if family not in ('log_linear', 'shared_convex'):
            raise ValueError('Explicit log_linear or shared_convex response family required')
        self.baseline, self.stimulated, self.family = baseline, stimulated, family
        self.log_baseline = np.log(baseline)
        self.beta = np.log(stimulated) - self.log_baseline

    def evaluate(self, response):
        if not np.isfinite(response):
            raise ValueError('Finite common response required')
        if self.family == 'log_linear':
            value = self.log_baseline + response*self.beta
            log_phi = value - logsumexp(value, axis=0)[None, :]
            phi = np.exp(log_phi)
            mean = (phi*self.beta).sum(axis=0)
            derivative = self.beta - mean[None, :]
            variance = (phi*derivative**2).sum(axis=0)
            second = np.broadcast_to(-variance[None, :], phi.shape)
        else:
            if not 0 <= response <= 1:
                raise ValueError('Shared convex response must lie in [0,1]')
            phi = (1-response)*self.baseline + response*self.stimulated
            log_phi = np.log(phi)
            derivative = (self.stimulated-self.baseline)/phi
            second = -derivative**2
        return log_phi, derivative, second


class PreparedProgramMixture:
    def __init__(self, counts, reference):
        counts = np.asarray(counts, float)
        if (counts.ndim != 1 or len(counts) != reference.baseline.shape[0] or not np.isfinite(counts).all()
                or np.any(counts < 0) or not np.isfinite(counts.sum()) or counts.sum() <= 0):
            raise ValueError('Aligned finite nonnegative counts with positive total required')
        self.counts, self.reference = counts, reference
        self.total, self.relative = float(counts.sum()), counts/counts.sum()
        self.components = reference.baseline.shape[1]
        self.integer_counts = bool(np.all(counts == np.floor(counts)))

    def evaluate(self, weights, response):
        weights = np.asarray(weights, float)
        if (weights.shape != (self.components,) or not np.isfinite(weights).all() or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-8)):
            raise ValueError('Finite feasible mixture simplex required')
        log_phi, derivative, _ = self.reference.evaluate(response)
        log_weights = np.full_like(weights, -np.inf)
        np.log(weights, out=log_weights, where=weights > 0)
        joint = log_phi + log_weights[None, :]
        log_probability = logsumexp(joint, axis=1)
        responsibilities = np.exp(joint-log_probability[:, None])
        gradient_weights = -(self.relative[:, None]*np.exp(log_phi-log_probability[:, None])).sum(axis=0)
        gradient_response = -float(np.sum(self.relative[:, None]*responsibilities*derivative))
        score = -float(self.relative @ log_probability)
        if not np.isfinite(score) or not np.isfinite(gradient_weights).all() or not np.isfinite(gradient_response):
            raise FloatingPointError('Nonfinite program mixture objective or score')
        return {'negative_log_score_per_read': score, 'gradient_weights': gradient_weights,
                'gradient_response': gradient_response, 'responsibilities': responsibilities,
                'log_probability': log_probability}


def information_diagnostic(prepared, weights, response, *, response_free=True, relative_tolerance=1e-8):
    weights = np.asarray(weights, float)
    prepared.evaluate(weights, response)
    log_phi, derivative, _ = prepared.reference.evaluate(response)
    phi = np.exp(log_phi)
    probability = phi @ weights
    composition = phi[:, :-1]-phi[:, -1:]
    response_derivative = (phi*weights[None, :]*derivative).sum(axis=1)
    weighted_composition = composition/np.sqrt(probability)[:, None]
    weighted_response = response_derivative/np.sqrt(probability)
    joint = np.column_stack((weighted_composition, weighted_response)) if response_free else weighted_composition
    singular = np.linalg.svd(joint, compute_uv=False)
    scale = singular[0] if len(singular) else 0.
    rank = int((singular > relative_tolerance*scale).sum()) if scale else 0
    smallest = float(singular[-1]**2) if len(singular) == joint.shape[1] and len(singular) else 0. if joint.shape[1] else None
    if response_free:
        if weighted_composition.shape[1]:
            coefficient = np.linalg.lstsq(weighted_composition, weighted_response, rcond=relative_tolerance)[0]
            residual = weighted_response-weighted_composition @ coefficient
        else:
            residual = weighted_response
        residual_information = float(residual @ residual)
    else:
        residual_information = None
    return {'free_parameters': joint.shape[1], 'tangent_rank': rank,
            'interior_tangent_full_rank': rank == joint.shape[1], 'smallest_information_eigenvalue_per_read': smallest,
            'response_information_after_composition_projection': residual_information,
            'scope': 'Local interior tangent diagnostic at fixed references, not global identification or a confidence interval'}
