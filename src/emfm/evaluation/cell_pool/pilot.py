"""Training-only branch fitting and separate predictive scoring of finite pools."""
from time import perf_counter

import numpy as np
from scipy.special import gammaln, xlogy

from emfm.models.cell_pool import (CellPoolSettings, expectation_step, fit_cell_pool_em,
                                  calibrated_pair_starts, cell_load_expectation_step)
from .direct import fit_direct_pairs


def _iid_omega(p):
    return [(1-p)**2, 2*p*(1-p), p*p]


def _em_record(fit):
    return {'cell_fractions': fit.cell_fractions.tolist(),
            'relative_rna_yields': fit.relative_rna_yields.tolist(),
            'count_probabilities': fit.count_probabilities_by_size.get(
                2, np.asarray(_iid_omega(fit.cell_fractions[0]))).tolist(),
            'log_likelihood': fit.log_likelihood_trace[-1],
            'initial_log_likelihood': fit.log_likelihood_trace[0],
            'iterations': fit.iterations, 'converged': fit.converged,
            'feasible': True, 'yield_on_numerical_bound': fit.yield_on_numerical_bound,
            'likelihood_trace': list(fit.log_likelihood_trace)}


def observed_loglik(counts, reference, parameters, settings, loads, *, weights=None):
    """Predict at already fixed parameters. This function never fits parameters."""
    weights = np.ones(len(counts)) if weights is None else np.asarray(weights)
    p = parameters['cell_fractions']
    alpha = np.log(parameters['relative_rna_yields'])
    if settings.observation_model == 'mean_only':
        r = np.asarray(p)*np.exp(alpha)
        q = np.asarray(reference)@(r/r.sum())
        y = np.asarray(counts)
        return float(weights@(gammaln(y.sum(axis=1)+1)-gammaln(y+1).sum(axis=1)
                              +xlogy(y, q).sum(axis=1)))
    extra = {'weights': weights, 'settings': settings,
             'count_probabilities': (parameters['count_probabilities']
                                     if settings.cell_count_prior == 'unrestricted' else None)}
    if settings.rna_yield_variation == 'cell_specific':
        return cell_load_expectation_step(counts, reference, 2, p, alpha,
                 load_distribution=loads, **extra).log_likelihood
    return expectation_step(counts, reference, 2, p, alpha, **extra).log_likelihood


def _select(candidates, tolerance):
    feasible = [i for i, c in enumerate(candidates)
                if c.get('feasible', False) and np.isfinite(c['log_likelihood'])]
    if not feasible:
        return None, [], False
    best = max(feasible, key=lambda i: candidates[i]['log_likelihood'])
    equivalent = [i for i in feasible if candidates[i]['log_likelihood']
                  >= candidates[best]['log_likelihood']-tolerance]
    params = np.asarray([np.r_[candidates[i]['cell_fractions'],
                               np.log(candidates[i]['relative_rna_yields']),
                               candidates[i]['count_probabilities']] for i in equivalent])
    ambiguous = len(equivalent) > 1 and float(np.ptp(params, axis=0).max()) > 1e-4
    return None if ambiguous else best, equivalent, ambiguous


def fit_variant(counts, reference, loads, variant, options, *, weights=None):
    """Fit a frozen branch using only training reads, reference and calibration.

    No truth, simulated latent counts, query reads or query labels are accepted.
    Nonconvergence, infeasible moments and ambiguity remain in the returned row.
    """
    started = perf_counter()
    settings = CellPoolSettings(**variant['settings']).validate()
    method = variant['method']
    initialization = variant.get('initialization', 'uniform')
    if method not in ('em', 'direct', 'moment') or initialization not in ('uniform', 'moments'):
        raise ValueError('Unknown explicitly configured method or initialization')
    if method in ('direct', 'moment') and (settings.rna_yield_variation != 'cell_specific'
                                           or settings.observation_model != 'finite_cells'):
        raise ValueError('This direct/moment control requires the calibrated finite-cell model')
    if method in ('direct', 'moment') and not settings.learn_rna_yields:
        raise ValueError('This direct/moment control estimates RNA yields; fixed-yield mode unsupported')
    if initialization == 'moments' and settings.rna_yield_variation != 'cell_specific':
        raise ValueError('Calibrated moments require the explicit cell-specific observation model')
    if method == 'moment' and (initialization != 'moments' or settings.cell_count_prior != 'unrestricted'):
        raise ValueError('Raw moment control requires unrestricted count law and moment roots')
    roots = None
    if initialization == 'moments':
        roots = calibrated_pair_starts(counts, reference, loads, weights=weights,
                   log_yield_bound=options['em']['log_yield_bound'], **options['moments'])
        starts = roots['candidates']
    else:
        starts = [{'cell_fractions': [.5, .5], 'log_yields': [0., 0.],
                   'count_probabilities': [.25, .5, .25]}]
    candidates = []
    for start in starts:
        try:
            if method == 'em':
                fit = fit_cell_pool_em(counts, reference, 2, weights=weights, settings=settings,
                        load_distribution=loads if settings.rna_yield_variation == 'cell_specific' else None,
                        initial_cell_fractions=start['cell_fractions'], initial_log_yields=start['log_yields'],
                        initial_count_probabilities=(start['count_probabilities']
                                                      if settings.cell_count_prior == 'unrestricted' else None),
                        **options['em'])
                candidate = _em_record(fit)
            elif method == 'direct':
                candidate = fit_direct_pairs(counts, reference, loads, weights=weights,
                         prior=settings.cell_count_prior, initial_p=start['cell_fractions'][0],
                         initial_log_yield=start['log_yields'][0],
                         initial_omega=start['count_probabilities'] if settings.cell_count_prior == 'unrestricted' else None,
                         **options['direct'])
            else:
                candidate = {'cell_fractions': start['cell_fractions'],
                             'relative_rna_yields': np.exp(start['log_yields']).tolist(),
                             'count_probabilities': start['count_probabilities'],
                             'iterations': 0, 'converged': None, 'feasible': True,
                             'yield_on_numerical_bound': False}
                candidate['log_likelihood'] = observed_loglik(counts, reference, candidate, settings, loads, weights=weights)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            candidate = {'feasible': False, 'exception_type': type(exc).__name__,
                         'exception': str(exc)}
        candidate['start'] = start
        candidates.append(candidate)
    selected, equivalent, ambiguous = _select(candidates, options['equivalent_tolerance'])
    return {'variant': variant['id'], 'method': method, 'settings': settings.to_dict(),
            'initialization': initialization, 'root_report': roots, 'candidates': candidates,
            'selected_index': selected, 'training_equivalent_indices': equivalent,
            'ambiguous': ambiguous,
            'status': ('ambiguous' if ambiguous else 'ok' if selected is not None else 'no_feasible_candidate'),
            'seconds': perf_counter()-started}


def evaluate_fitted(row, query_counts, reference, loads, true_fraction):
    """Attach accuracy/query metrics *after* frozen training-only selection."""
    result = dict(row)
    selected = row['selected_index']
    result['metrics'] = None
    if selected is not None:
        candidate = row['candidates'][selected]
        settings = CellPoolSettings(**row['settings'])
        ll = observed_loglik(query_counts, reference, candidate, settings, loads)
        p = candidate['cell_fractions'][0]
        result['metrics'] = {'estimated_A_cell_fraction': p,
                             'A_fraction_error': p-true_fraction,
                             'A_fraction_squared_error': (p-true_fraction)**2,
                             'query_loglik_per_pool': ll/len(query_counts),
                             'converged': candidate['converged'],
                             'iterations': candidate['iterations'],
                             'yield_on_numerical_bound': candidate['yield_on_numerical_bound']}
    return result
