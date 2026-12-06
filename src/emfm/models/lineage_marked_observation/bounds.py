"""Two-component sensitivity envelopes for uncertain mark retention.

These are fixed-parameter model envelopes, not confidence intervals. The
optimization reduces posterior odds to a positive linear-fractional ratio.
"""
import numpy as np
from scipy.special import expit

from .kernel import _parameters, component_posterior, log_observation_mass


def _ratio_extreme(a_num, v_num, a_den, v_den, lower, upper, maximize):
    left = (a_num + v_num @ lower) / (a_den + v_den @ upper)
    right = (a_num + v_num @ upper) / (a_den + v_den @ lower)
    for _ in range(80):
        middle = (left + right) / 2
        coefficient = v_num - middle * v_den
        corner = np.where(coefficient >= 0, upper, lower) if maximize else np.where(coefficient >= 0, lower, upper)
        residual = a_num - middle * a_den + coefficient @ corner
        if residual > 0:
            left = middle
        else:
            right = middle
    coefficient = v_num - ((left + right) / 2) * v_den
    corner = np.where(coefficient >= 0, upper, lower) if maximize else np.where(coefficient >= 0, lower, upper)
    ratio = (a_num + v_num @ corner) / (a_den + v_den @ corner)
    return float(ratio), corner


def two_component_retention_envelope(counts, weights, b, alpha, lower, upper, *, minimum=2):
    counts, weights, b, alpha = np.asarray(counts), np.asarray(weights, float), np.asarray(b, float), np.asarray(alpha, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if b.shape != (2,) or alpha.ndim != 2 or alpha.shape[0] != 2 or counts.shape != (alpha.shape[1],):
        raise ValueError('Exactly two components and one retained mark vector required')
    if lower.shape != counts.shape or upper.shape != counts.shape or np.any(lower > upper):
        raise ValueError('Aligned ordered retention bounds required')
    _parameters(b, alpha, lower)
    _parameters(b, alpha, upper)
    # Also validate weights, observed counts and feasible lower-corner support.
    component_posterior(counts[None], weights, b, alpha, lower, minimum=minimum)
    base = log_observation_mass(counts[None], b, alpha, np.ones(len(counts)), minimum=minimum)[0] + np.log(weights)
    args = (1-b[1], b[1]*alpha[1], 1-b[0], b[0]*alpha[0], lower, upper)
    r_min, q_min = _ratio_extreme(*args, maximize=False)
    r_max, q_max = _ratio_extreme(*args, maximize=True)
    log_constant, exponent = base[0] - base[1], int(counts.sum()) + 1
    return {'component0_lower': float(expit(log_constant + exponent*np.log(r_min))),
            'component0_upper': float(expit(log_constant + exponent*np.log(r_max))),
            'argmin_retention': q_min.tolist(), 'argmax_retention': q_max.tolist(),
            'ratio_lower': r_min, 'ratio_upper': r_max, 'fixed_parameter_model_envelope': True,
            'confidence_interval': False, 'floating_point_interval_arithmetic_certified': False}


def two_component_forecast_envelope(posterior_envelope, component_values):
    values = np.asarray(component_values, float)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError('Two finite fixed component forecast values required')
    endpoints = [values[1] + (values[0]-values[1])*posterior_envelope[key]
                 for key in ('component0_lower', 'component0_upper')]
    return {'lower': float(min(endpoints)), 'upper': float(max(endpoints)),
            'fixed_parameter_model_envelope': True, 'confidence_interval': False}
