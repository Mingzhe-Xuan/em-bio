"""Three-timepoint invariant under explicitly common/relative capture.

This is an estimating equation, not a likelihood or confidence interval.
"""
import numpy as np

from .settings import LineageMomentSettings


def growth_from_observed_totals(times, harvest_fractions, observed_totals, *, settings,
                                relative_capture=None):
    """Mandatory simpler first-moment control under the same capture assumption.

    The unknown number of initial clones and common capture factor both cancel.
    This works with unequal intervals; it reports each interval separately.
    """
    settings.validate()
    t, h, total = [np.asarray(value, dtype=float) for value in (times, harvest_fractions, observed_totals)]
    if (t.ndim != 1 or len(t) < 2 or h.shape != t.shape or total.shape != t.shape
            or any(not np.isfinite(v).all() for v in (t, h, total)) or np.any(np.diff(t) <= 0)
            or np.any(h <= 0) or np.any(h > 1) or np.any(h[:-1] >= 1) or np.any(total <= 0)):
        raise ValueError('Increasing times, known destructive fractions and positive observed totals required')
    if settings.capture_model == 'common_unknown':
        if relative_capture is not None:
            raise ValueError('Relative capture requires explicit known_relative setting')
        relative = np.ones(len(t))
    else:
        relative = np.asarray(relative_capture, dtype=float)
        if relative.shape != t.shape or not np.isfinite(relative).all() or np.any(relative <= 0):
            raise ValueError('Externally calibrated positive relative captures required')
    corrected = total/(h*relative)
    multiplier = corrected[1:]/((1-h[:-1])*corrected[:-1])
    return {'interval_multipliers': multiplier.tolist(),
            'interval_net_growth_rates': (np.log(multiplier)/np.diff(t)).tolist(),
            'scope': 'First-moment control with common/relative capture; different rates can reflect model or sampling failure.'}


def estimate_mode(times, harvest_fractions, observed_modes, *, settings,
                  relative_capture=None, denominator_tolerance=1e-12):
    settings.validate()
    t, h, u = [np.asarray(value, dtype=float) for value in (times, harvest_fractions, observed_modes)]
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (t, h, u)):
        raise ValueError('Exactly three finite times, fractions and observed modes required')
    gaps = np.diff(t)
    if np.any(gaps <= 0) or not np.isclose(gaps[0], gaps[1], rtol=1e-12, atol=1e-12):
        raise ValueError('Three equally spaced increasing times required')
    if np.any(h <= 0) or np.any(h > 1) or np.any(h[:2] >= 1):
        raise ValueError('Known destructive fractions in (0,1), final fraction at most1 required')
    if not np.isfinite(denominator_tolerance) or denominator_tolerance <= 0:
        raise ValueError('Positive explicit numerical denominator tolerance required')
    if settings.capture_model == 'common_unknown':
        if relative_capture is not None:
            raise ValueError('Relative capture requires explicit known_relative setting')
        relative = np.ones(3)
    else:
        relative = np.asarray(relative_capture, dtype=float)
        if relative.shape != (3,) or not np.isfinite(relative).all() or np.any(relative <= 0):
            raise ValueError('Three externally calibrated positive relative captures required')
    v = u/(h*relative)
    numerator = v[2]-v[1]
    denominator = (1-h[1])*v[1]-(1-h[0])*v[0]
    result = {'settings': settings.to_dict(), 'corrected_modes': v.tolist(),
              'numerator': float(numerator), 'denominator': float(denominator),
              'denominator_tolerance': denominator_tolerance,
              'status': None, 'multiplier': None, 'rate': None,
              'scope': 'Constant-rate estimating equation; no finite-sample CI or general identifiability guarantee.'}
    if abs(denominator) <= denominator_tolerance*(1+np.max(np.abs(v))):
        result['status'] = 'weak_numerical_denominator'
        return result
    multiplier = numerator/denominator
    if not np.isfinite(multiplier) or multiplier <= 0:
        result['status'] = 'nonpositive_or_nonfinite_multiplier'
        return result
    result.update(status='ok', multiplier=float(multiplier), rate=float(np.log(multiplier)/gaps[0]))
    return result


def estimate_symmetric_rates(times, harvest_fractions, total_modes, contrast_modes, *, settings,
                             relative_capture=None, denominator_tolerance=1e-12):
    """Only the symmetric balanced two-state hypothesis; not general cell fate."""
    settings.validate()
    if settings.rate_model != 'two_type_symmetric_constant':
        raise ValueError('Explicit symmetric balanced two-state hypothesis required')
    plus = estimate_mode(times, harvest_fractions, total_modes, settings=settings,
                         relative_capture=relative_capture, denominator_tolerance=denominator_tolerance)
    minus = estimate_mode(times, harvest_fractions, contrast_modes, settings=settings,
                          relative_capture=relative_capture, denominator_tolerance=denominator_tolerance)
    result = {'total': plus, 'contrast': minus, 'status': 'mode_failure',
              'net_growth_rate': None, 'switching_rate': None,
              'unidentified': ['individual_birth_rate', 'individual_death_rate', 'absolute_capture_probability'],
              'required_mean_state_balance': [0.5, 0.5]}
    if plus['status'] != 'ok' or minus['status'] != 'ok':
        return result
    switching = (plus['rate']-minus['rate'])/4
    if switching < 0:
        result['status'] = 'negative_switching_rate'
        result['unconstrained_switching_rate'] = switching
        return result
    result.update(status='ok', net_growth_rate=plus['rate'], switching_rate=switching)
    return result
