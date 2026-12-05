"""Optional two-state diagonal-scaling invariant, distinct from spectral recovery."""
from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ScalingInvariantSettings:
    diagonal_structure: str = 'unrestricted'
    minimum_log_odds: float = 1e-10

    def validate(self):
        if self.diagonal_structure not in ('unrestricted', 'equal_generator_diagonal'):
            raise ValueError('Unknown diagonal_structure')
        if isinstance(self.minimum_log_odds, bool) or not math.isfinite(self.minimum_log_odds) or self.minimum_log_odds <= 0:
            raise ValueError('Positive finite numerical log-odds threshold required')
        return self


def two_state_scaling_invariant(operator, delta, *, settings=None):
    """R=C00*C11/(C01*C10) is invariant to arbitrary positive row/column scaling.

    For C=D_l exp(A delta) D_r, a constant real 2-state Metzler A gives
    gap(A) >= 2*atanh(R**(-1/2))/delta. Equality requires A00=A11.
    This is not a point estimate of the general gap or physical switching rates.
    """
    settings = (settings or ScalingInvariantSettings()).validate()
    C = np.asarray(operator, dtype=float)
    if C.shape != (2, 2) or not np.all(np.isfinite(C)):
        raise ValueError('Finite 2 by 2 operator required')
    if isinstance(delta, bool) or not math.isfinite(delta) or delta <= 0:
        raise ValueError('Positive finite time interval required')
    result = {'status': 'not_fitted', 'settings': asdict(settings), 'association_log_odds': None,
              'spectral_gap_lower_bound': None, 'gap_if_equal_generator_diagonal': None,
              'general_gap_point_identified': False, 'state_specific_switch_rates_identified': False,
              'finite_sample_confidence_bound_established': False}
    if np.any(C <= 0):
        result['status'] = 'nonpositive_entry_no_finite_association'
        return result
    log_odds = float(np.log(C[0, 0])+np.log(C[1, 1])-np.log(C[0, 1])-np.log(C[1, 0]))
    result['association_log_odds'] = log_odds
    if log_odds <= 0:
        result['status'] = 'nonpositive_determinant'
        return result
    if log_odds <= settings.minimum_log_odds:
        result['status'] = 'weak_numerical_determinant'
        return result
    bound = float(2*np.arctanh(np.exp(-log_odds/2))/delta)
    if not math.isfinite(bound):
        result['status'] = 'nonfinite_bound'
        return result
    result['spectral_gap_lower_bound'] = bound
    if settings.diagonal_structure == 'equal_generator_diagonal':
        result['gap_if_equal_generator_diagonal'] = bound
    result['status'] = 'ok_conditional_bound'
    return result


def two_lag_scaling_gap(first_operator, second_operator, first_delta, second_delta, *, numerical_tolerance=1e-9):
    """Optional exact 2:1 lag identity, without equal generator diagonals.

    Both operators must propagate the SAME constant two-state A. Positive arbitrary
    type capture scales may differ at all three times. No finite-sample CI is implied.
    """
    if not math.isfinite(numerical_tolerance) or numerical_tolerance <= 0:
        raise ValueError('Positive finite numerical tolerance required')
    first = two_state_scaling_invariant(first_operator, first_delta)
    second = two_state_scaling_invariant(second_operator, second_delta)
    if not math.isclose(second_delta, 2*first_delta, rel_tol=1e-10, abs_tol=0):
        raise NotImplementedError('Only exact 2:1 positive lag ratio is implemented')
    result = {'status': 'not_fitted', 'spectral_gap': None, 'relative_coupling_fraction': None,
              'first_association': first, 'second_association': second,
              'finite_sample_confidence_coverage_established': False,
              'common_absolute_growth_identified': False, 'individual_switch_rates_identified': False}
    if first['status'] != 'ok_conditional_bound' or second['status'] != 'ok_conditional_bound':
        result['status'] = 'invalid_single_lag_invariant'
        return result
    def log_expm1(x):
        return float(np.log(np.expm1(x))) if x < 50 else float(x+np.log1p(-np.exp(-x)))
    log_ratio = log_expm1(first['association_log_odds'])-log_expm1(second['association_log_odds'])
    result['log_pair_saturation_ratio'] = log_ratio
    if log_ratio <= np.log(4.)+numerical_tolerance:
        result['status'] = 'inconsistent_or_weak_temporal_ratio'
        return result
    if log_ratio/2 > 700:
        result['status'] = 'temporal_ratio_numerical_overflow'
        return result
    x = float(np.arccosh(np.exp(log_ratio/2)/2))
    theta = float(np.exp(-log_expm1(first['association_log_odds'])-2*np.log(np.sinh(x))))
    result['spectral_gap_candidate'] = 2*x/first_delta
    result['relative_coupling_fraction'] = theta
    if not math.isfinite(theta) or theta <= 0 or theta > 1+numerical_tolerance:
        result['status'] = 'inconsistent_coupling_fraction'
        return result
    result['spectral_gap'] = result['spectral_gap_candidate']
    result['status'] = 'ok_two_lag_conditional'
    return result
