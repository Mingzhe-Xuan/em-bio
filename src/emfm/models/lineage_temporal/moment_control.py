"""Same-information constrained moment fit; not a count likelihood or new EM solver."""
from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


@dataclass(frozen=True)
class TemporalMomentSettings:
    maximum_diagonal_contrast: float = 3.
    minimum_coupling: float = 1e-6
    maximum_coupling: float = 3.
    maximum_log_capture_ratio: float = 12.
    max_nfev: int = 400
    starts: tuple = ((0., .3), (.5, .3), (-.5, .3))
    boundary_tolerance: float = 1e-6
    ambiguity_objective_tolerance: float = 1e-8
    ambiguity_gap_tolerance: float = 1e-3

    def validate(self):
        for name in ('maximum_diagonal_contrast', 'minimum_coupling', 'maximum_coupling',
                     'maximum_log_capture_ratio', 'boundary_tolerance',
                     'ambiguity_objective_tolerance', 'ambiguity_gap_tolerance'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError('Finite positive '+name+' required')
        if self.minimum_coupling >= self.maximum_coupling or type(self.max_nfev) is not int or self.max_nfev < 1:
            raise ValueError('Invalid coupling bounds or evaluation budget')
        if not self.starts:
            raise ValueError('At least one fixed start required')
        for delta, coupling in self.starts:
            if not -self.maximum_diagonal_contrast < delta < self.maximum_diagonal_contrast or not self.minimum_coupling < coupling < self.maximum_coupling:
                raise ValueError('Fixed starts must lie strictly inside search bounds')
        return self


def fit_temporal_moment_control(operators, lags, *, settings=None):
    """Fit all four row log-odds, rather than just two cross-ratios.

    Positive two-type propagators admit the constant diagonal gauge b=c=k>0.
    Common growth is omitted. Unknown late capture cancels within rows; the SAME
    early type capture ratio is a shared nuisance across lags. This is a finite
    nonlinear least-squares control, not a proof of global/statistical identification.
    """
    settings = (settings or TemporalMomentSettings()).validate()
    matrices, lags = np.asarray(operators, dtype=float), np.asarray(lags, dtype=float)
    if matrices.shape != (2, 2, 2) or lags.shape != (2,) or not np.all(np.isfinite(matrices)):
        raise ValueError('Exactly two finite 2 by 2 operators required')
    if not np.all(np.isfinite(lags)) or np.any(lags <= 0) or lags[1] <= lags[0]:
        raise ValueError('Two finite positive increasing lags required')
    result = {'status': 'not_fitted', 'settings': asdict(settings), 'spectral_gap': None,
              'starts': [], 'finite_sample_uncertainty_established': False,
              'count_likelihood_used': False, 'global_optimum_certified': False,
              'physical_individual_switch_rates_identified': False}
    if np.any(matrices <= 0):
        result['status'] = 'nonpositive_operator_entry'
        return result
    observed = np.log(matrices[:, :, 0])-np.log(matrices[:, :, 1])
    lower = np.array([-settings.maximum_diagonal_contrast, math.log(settings.minimum_coupling), -settings.maximum_log_capture_ratio])
    upper = np.array([settings.maximum_diagonal_contrast, math.log(settings.maximum_coupling), settings.maximum_log_capture_ratio])
    def residual(parameters):
        contrast, log_coupling, log_capture = parameters
        coupling = math.exp(log_coupling)
        A = np.array([[contrast, coupling], [coupling, -contrast]])
        prediction = []
        for lag in lags:
            B = expm(A*lag)
            prediction.append(np.log(B[:, 0])-np.log(B[:, 1])+log_capture)
        return (np.asarray(prediction)-observed).ravel()
    solutions = []
    for contrast, coupling in settings.starts:
        fit = least_squares(residual, [contrast, math.log(coupling), 0.], bounds=(lower, upper),
                            max_nfev=settings.max_nfev, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        gap = float(2*math.hypot(fit.x[0], math.exp(fit.x[1])))
        row = {'converged': bool(fit.success), 'status': int(fit.status), 'nfev': int(fit.nfev),
               'parameters': fit.x.tolist(), 'squared_residual': float(2*fit.cost), 'spectral_gap': gap,
               'near_search_boundary': bool(np.any(fit.x-lower < settings.boundary_tolerance) or
                                            np.any(upper-fit.x < settings.boundary_tolerance))}
        result['starts'].append(row)
        if fit.success: solutions.append(row)
    if not solutions:
        result['status'] = 'optimizer_budget_exhausted'
        return result
    best = min(solutions, key=lambda r: r['squared_residual'])
    result['best_candidate'] = best
    if best['near_search_boundary']:
        result['status'] = 'parameter_at_search_boundary'
        return result
    close = [r for r in solutions if r['squared_residual'] <= best['squared_residual']+settings.ambiguity_objective_tolerance]
    if np.ptp([r['spectral_gap'] for r in close]) > settings.ambiguity_gap_tolerance:
        result['status'] = 'multiple_near_equal_moment_fits'
        return result
    result['spectral_gap'] = best['spectral_gap']
    result['squared_residual'] = best['squared_residual']
    result['status'] = 'ok_constrained_moment_fit'
    return result
