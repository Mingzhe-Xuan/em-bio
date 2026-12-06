"""Exact source-allocation EM with a concave one-dimensional response M-step."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import brentq, minimize

from .model import information_diagnostic


@dataclass(frozen=True)
class ProgramFitSettings:
    response_bounds: tuple = (0., 1.)
    max_iterations: int = 2000
    score_tolerance: float = 1e-6
    objective_tolerance: float = 1e-11
    root_tolerance: float = 1e-12
    monotonic_tolerance: float = 1e-10

    def validate(self, reference):
        bounds = np.asarray(self.response_bounds, float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
            raise ValueError('Ordered finite response bounds required')
        if reference.family == 'shared_convex' and (bounds[0] < 0 or bounds[1] > 1):
            raise ValueError('Convex response bounds must stay within [0,1]')
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('Positive explicit iteration budget required')
        values = [self.score_tolerance, self.objective_tolerance, self.root_tolerance, self.monotonic_tolerance]
        if any(not np.isfinite(value) or value <= 0 for value in values):
            raise ValueError('Positive finite score, objective, root and monotonic tolerances required')
        return self


def _stationarity(answer, weights, response, settings):
    gap = max(0., float(answer['gradient_weights'] @ weights-answer['gradient_weights'].min()))
    lower, upper = settings.response_bounds
    gradient = answer['gradient_response']
    projected = (0. if lower == upper else max(0., -gradient) if response <= lower+1e-10
                 else max(0., gradient) if response >= upper-1e-10 else abs(gradient))
    return gap, projected


def _response_m_step(prepared, allocated, previous, settings):
    lower, upper = settings.response_bounds
    if lower == upper:
        return lower, 'fixed', 0
    evaluations = 0
    def derivative(value):
        nonlocal evaluations
        evaluations += 1
        _, first, _ = prepared.reference.evaluate(value)
        return float(np.sum(allocated*first))
    left, right = derivative(lower), derivative(upper)
    _, _, curvature = prepared.reference.evaluate((lower+upper)/2)
    if abs(left) < settings.root_tolerance and abs(right) < settings.root_tolerance and abs(np.sum(allocated*curvature)) < settings.root_tolerance:
        return previous, 'flat_Q_retain_previous', evaluations
    if left <= 0:
        return lower, 'lower_boundary', evaluations
    if right >= 0:
        return upper, 'upper_boundary', evaluations
    root = brentq(derivative, lower, upper, xtol=settings.root_tolerance, rtol=1e-14)
    return float(root), 'concave_Q_root', evaluations


def fit_program_mixture(prepared, *, solver='em', initial_weights=None, initial_response=None, settings=None):
    started = perf_counter()
    settings = (settings or ProgramFitSettings()).validate(prepared.reference)
    if solver not in ('em', 'direct'):
        raise ValueError('Explicit em or same-likelihood direct solver required')
    weights = np.full(prepared.components, 1/prepared.components) if initial_weights is None else np.asarray(initial_weights, float).copy()
    if np.any(weights <= 0):
        raise ValueError('Strictly positive common simplex initialization required')
    lower, upper = settings.response_bounds
    response = (lower+upper)/2 if initial_response is None else float(initial_response)
    if not lower <= response <= upper:
        raise ValueError('Initial response outside declared bounds')
    answer = prepared.evaluate(weights, response)
    history = [answer['negative_log_score_per_read']]
    response_steps, response_evaluations = [], 0
    converged, message, iterations = False, 'iteration_budget_exhausted', 0
    if solver == 'em':
        for iterations in range(1, settings.max_iterations+1):
            allocated = prepared.relative[:, None]*answer['responsibilities']
            updated_weights = allocated.sum(axis=0)
            updated_weights /= updated_weights.sum()
            updated_response, kind, evaluations = _response_m_step(prepared, allocated, response, settings)
            updated = prepared.evaluate(updated_weights, updated_response)
            value = updated['negative_log_score_per_read']
            if value > history[-1]+settings.monotonic_tolerance:
                raise FloatingPointError('Exact program EM observed log score decreased')
            change = abs(value-history[-1])
            history.append(value)
            weights, response, answer = updated_weights, updated_response, updated
            response_steps.append(kind)
            response_evaluations += evaluations
            if max(_stationarity(answer, weights, response, settings)) <= settings.score_tolerance and change <= settings.objective_tolerance:
                converged, message = True, 'local_stationarity_and_objective_tolerances'
                break
        evaluations = len(history)
    else:
        def objective(vector):
            value = prepared.evaluate(vector[:-1], vector[-1])
            return value['negative_log_score_per_read'], np.r_[value['gradient_weights'], value['gradient_response']]
        result = minimize(objective, np.r_[weights, response], jac=True, method='SLSQP',
                          bounds=[(0., 1.)]*prepared.components+[(lower, upper)],
                          constraints=[{'type': 'eq', 'fun': lambda v: v[:-1].sum()-1,
                                        'jac': lambda v: np.r_[np.ones(prepared.components), 0.]}],
                          options={'maxiter': settings.max_iterations, 'ftol': settings.objective_tolerance})
        weights, response = result.x[:-1], float(result.x[-1])
        if np.any(weights < -1e-10) or abs(weights.sum()-1) > 1e-8:
            raise FloatingPointError('Direct solver returned infeasible proportions')
        weights = np.maximum(weights, 0.)
        weights /= weights.sum()
        answer = prepared.evaluate(weights, response)
        history.append(answer['negative_log_score_per_read'])
        converged = bool(result.success) and max(_stationarity(answer, weights, response, settings)) <= settings.score_tolerance
        message, iterations, evaluations = str(result.message), int(result.nit), int(result.nfev)
    gap, state_score = _stationarity(answer, weights, response, settings)
    return {'weights': weights, 'response': response, 'solver': solver, 'converged': converged,
            'status': 'converged_local_stationary' if converged else 'failed_convergence_gate',
            'message': message, 'iterations': iterations, 'seconds': perf_counter()-started,
            'negative_log_score_per_read': answer['negative_log_score_per_read'],
            'objective_history_per_read': history, 'objective_evaluations': evaluations,
            'composition_frank_wolfe_gap': gap, 'projected_response_score': state_score,
            'response_m_steps': response_steps, 'response_Q_evaluations': response_evaluations,
            'integer_counts_input': prepared.integer_counts,
            'objective_kind': 'conditional_multinomial' if prepared.integer_counts else 'weighted_log_score_not_exact_count_likelihood',
            'information': information_diagnostic(prepared, weights, response, response_free=lower != upper),
            'global_optimum_certified': False, 'cell_number_proportions_identified': False}
