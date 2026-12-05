"""Exact finite-state prototype for RNA from known-size random cell pools.

This models a shared latent CELL count per pool before generating reads.
It has no claim of novelty, biological validity or ordinary-bulk applicability.
"""

from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, xlogy

from ..count_mixture import fit_count_mixture
from .settings import CellPoolSettings


@dataclass(frozen=True)
class EStep:
    log_likelihood: float
    expected_cells: np.ndarray
    expected_reads: np.ndarray
    states_by_size: dict[int, np.ndarray]
    depth_exposure_by_size: dict[int, np.ndarray]
    posterior_by_pool: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class PoolEMResult:
    cell_fractions: np.ndarray
    relative_rna_yields: np.ndarray
    log_likelihood_trace: tuple[float, ...]
    iterations: int
    converged: bool
    yield_on_numerical_bound: bool
    settings: dict
    count_probabilities_by_size: dict[int, np.ndarray]


@dataclass(frozen=True)
class _Input:
    counts: np.ndarray
    reference: np.ndarray
    sizes: np.ndarray
    weights: np.ndarray
    states: dict[int, np.ndarray]


def _compositions(size: int, types: int, limit: int) -> np.ndarray:
    number = comb(size + types - 1, types - 1)
    if number > limit:
        raise ValueError(f"Pool count enumeration needs {number} states; limit={limit}")

    def generate(remaining, dimensions, prefix=()):
        if dimensions == 1:
            yield prefix + (remaining,)
        else:
            for count in range(remaining + 1):
                yield from generate(remaining-count, dimensions-1, prefix+(count,))

    return np.asarray(list(generate(size, types)), dtype=float)


def _prepare(counts, reference, pool_sizes, weights, max_states, *, enumerate_states=True) -> _Input:
    counts = np.asarray(counts, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if counts.ndim != 2 or reference.ndim != 2 or not all(counts.shape) or not all(reference.shape):
        raise ValueError("Counts must be pools x genes; reference must be genes x types")
    if counts.shape[1] != reference.shape[0]:
        raise ValueError("Count and reference gene dimensions differ")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Read counts must be finite nonnegative integers")
    if np.any(counts.sum(axis=1) < 1):
        raise ValueError("Each observed pool needs at least one read")
    if not np.all(np.isfinite(reference)) or np.any(reference < 0):
        raise ValueError("Reference probabilities must be finite and nonnegative")
    if not np.allclose(reference.sum(axis=0), 1., atol=1e-12, rtol=0):
        raise ValueError("Reference columns must already be normalized")
    sizes = np.broadcast_to(np.asarray(pool_sizes, dtype=float), (len(counts),)).copy()
    if not np.all(np.isfinite(sizes)) or np.any(sizes < 1) or np.any(sizes != np.floor(sizes)):
        raise ValueError("Known pool cell numbers must be positive integers")
    weights = np.ones(len(counts)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (len(counts),) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Pool weights must be finite and strictly positive")
    if not isinstance(max_states, int) or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    states = ({int(size): _compositions(int(size), reference.shape[1], max_states)
               for size in np.unique(sizes)} if enumerate_states else {})
    return _Input(counts, reference, sizes.astype(int), weights, states)


def _parameters(reference, cell_fractions, log_yields):
    types = reference.shape[1]
    p = np.asarray(cell_fractions, dtype=float)
    alpha = np.asarray(log_yields, dtype=float)
    if p.shape != (types,) or alpha.shape != (types,):
        raise ValueError("Cell fractions and log yields must match reference types")
    if not np.all(np.isfinite(p)) or np.any(p < 0) or not np.isclose(p.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError("Cell fractions must lie on the probability simplex")
    if not np.all(np.isfinite(alpha)):
        raise ValueError("Log RNA yields must be finite")
    return p, alpha-alpha[-1]


def _count_prior(states, size, p):
    return (gammaln(size+1)-gammaln(states+1).sum(axis=1)
            + xlogy(states, p).sum(axis=1))


def _initialize_count_probabilities(data, p, setting, supplied):
    if setting == "multinomial":
        if supplied is not None:
            raise ValueError("Custom count probabilities require unrestricted cell_count_prior")
        return None
    if len(data.states) != 1:
        raise NotImplementedError("Unrestricted count prior currently requires one common pool size")
    size, states = next(iter(data.states.items()))
    probabilities = (np.exp(_count_prior(states, size, p)) if supplied is None
                     else np.asarray(supplied, dtype=float))
    if (probabilities.shape != (len(states),) or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("Count probabilities must form a simplex in enumerated state order")
    return {size: probabilities.copy()}


def _expectation(data: _Input, p, alpha, count_probabilities=None) -> EStep:
    cell_stats = np.zeros((len(data.counts), len(p)))
    read_stats = np.zeros_like(cell_stats)
    posterior = []
    exposure = {size: np.zeros(len(states)) for size, states in data.states.items()}
    cache = {}
    for size, states in data.states.items():
        masses = states*np.exp(alpha)
        gene_masses = masses@data.reference.T
        gene_probabilities = gene_masses/masses.sum(axis=1, keepdims=True)
        if count_probabilities is None:
            prior = _count_prior(states, size, p)
        else:
            prior = np.full(len(states), -np.inf)
            np.log(count_probabilities[size], out=prior, where=count_probabilities[size]>0)
        cache[size] = masses, gene_masses, gene_probabilities, prior
    likelihood = 0.
    for row, (y, size, weight) in enumerate(zip(data.counts, data.sizes, data.weights)):
        masses, gene_masses, gene_probabilities, prior = cache[int(size)]
        joint = prior+xlogy(y[None, :], gene_probabilities).sum(axis=1)
        normalizer = logsumexp(joint)
        if not np.isfinite(normalizer):
            raise ValueError("Observed reads have zero probability under every latent pool")
        gamma = np.exp(joint-normalizer)
        depth = y.sum()
        constant = gammaln(depth+1)-gammaln(y+1).sum()
        likelihood += weight*(normalizer+constant)
        cell_stats[row] = gamma@data.states[int(size)]
        # Impossible gene/type paths have exactly zero posterior read mass.
        ratio = np.divide(y[None, :], gene_masses, out=np.zeros_like(gene_masses), where=gene_masses>0)
        read_stats[row] = np.sum(gamma[:, None]*masses*(ratio@data.reference), axis=0)
        exposure[int(size)] += weight*depth*gamma
        posterior.append(gamma)
    return EStep(float(likelihood), cell_stats, read_stats,
                 data.states, exposure, tuple(posterior))


def expectation_step(counts, reference, pool_sizes, cell_fractions, log_yields,
                     *, weights=None, max_states=50_000, settings=None,
                     count_probabilities=None, load_distribution=None) -> EStep:
    """Posterior cell/read counts; optional weights allow tiny population checks."""
    settings = (CellPoolSettings() if settings is None else settings).validate()
    if settings.rna_yield_variation == 'cell_specific':
        from .cell_loads import cell_load_expectation_step
        return cell_load_expectation_step(counts, reference, pool_sizes, cell_fractions, log_yields,
                                           weights=weights, max_states=max_states, settings=settings,
                                           count_probabilities=count_probabilities,
                                           load_distribution=load_distribution)
    if load_distribution is not None:
        raise ValueError("Load calibration requires explicit cell_specific settings")
    if settings.observation_model != "finite_cells":
        raise ValueError("Mean-only control has no latent-cell expectation step")
    data = _prepare(counts, reference, pool_sizes, weights, max_states)
    p, alpha = _parameters(data.reference, cell_fractions, log_yields)
    omega = _initialize_count_probabilities(data, p, settings.cell_count_prior, count_probabilities)
    return _expectation(data, p, alpha, omega)


def _yield_q_negative(alpha_free, stats, observed_reads):
    alpha = np.r_[alpha_free, 0.]
    value = -float(observed_reads@alpha)
    gradient = -observed_reads.copy()
    for size, states in stats.states_by_size.items():
        log_states = np.full_like(states, -np.inf)
        np.log(states, out=log_states, where=states>0)
        logits = log_states+alpha
        normalizer = logsumexp(logits, axis=1)
        h = np.exp(logits-normalizer[:, None])
        exposure = stats.depth_exposure_by_size[size]
        value += float(exposure@normalizer)
        gradient += exposure@h
    return value, gradient[:-1]


def fit_cell_pool_em(counts, reference, pool_sizes, *, weights=None,
                     initial_cell_fractions=None, initial_log_yields=None,
                     max_iterations=2_000, tolerance=1e-10,
                     log_yield_bound=12., max_states=50_000, settings=None,
                     initial_count_probabilities=None, load_distribution=None) -> PoolEMResult:
    """Exact-enumeration EM for a fixed reference and shared within-type yields.

    The last type has relative yield one. The explicit log-yield box is a
    numerical/model constraint; boundary solutions are reported, not hidden.
    EM guarantees local optimization behavior, not unique global likelihood.
    """
    settings = (CellPoolSettings() if settings is None else settings).validate()
    if settings.rna_yield_variation == 'cell_specific':
        from .cell_loads import fit_cell_specific_pool_em
        return fit_cell_specific_pool_em(counts, reference, pool_sizes, weights=weights,
                                         initial_cell_fractions=initial_cell_fractions,
                                         initial_log_yields=initial_log_yields,
                                         max_iterations=max_iterations, tolerance=tolerance,
                                         log_yield_bound=log_yield_bound, max_states=max_states,
                                         settings=settings, initial_count_probabilities=initial_count_probabilities,
                                         load_distribution=load_distribution)
    if load_distribution is not None:
        raise ValueError("Load calibration requires explicit cell_specific settings")
    data = _prepare(counts, reference, pool_sizes, weights, max_states,
                    enumerate_states=settings.observation_model == "finite_cells")
    types = data.reference.shape[1]
    if not isinstance(max_iterations, int) or max_iterations < 1 or not 0 < tolerance < 1:
        raise ValueError("Positive max_iterations and tolerance in (0,1) required")
    if not np.isfinite(log_yield_bound) or not 0 < log_yield_bound <= 100:
        raise ValueError("log_yield_bound must be in (0,100]")
    p, alpha = _parameters(data.reference,
                          np.full(types, 1/types) if initial_cell_fractions is None else initial_cell_fractions,
                          np.zeros(types) if initial_log_yields is None else initial_log_yields)
    if np.any(np.abs(alpha[:-1]) > log_yield_bound):
        raise ValueError("Initial relative log yields exceed the explicit bound")
    if settings.observation_model == "mean_only":
        if initial_count_probabilities is not None:
            raise ValueError("Mean-only control has no latent count probabilities")
        read_initial = p*np.exp(alpha)
        read_initial /= read_initial.sum()
        original = fit_count_mixture(data.weights@data.counts, data.reference,
                                     solver="em", initial=read_initial,
                                     max_iter=max_iterations, tol=tolerance)
        cells = original['weights']/np.exp(alpha)
        cells /= cells.sum()
        depths = data.counts.sum(axis=1)
        constant = float(data.weights@(gammaln(depths+1)-gammaln(data.counts+1).sum(axis=1)))
        total = float(data.weights@depths)
        history = tuple(constant-total*v for v in original['objective_history_per_read'])
        return PoolEMResult(cells, np.exp(alpha), history, original['iterations'],
                            original['converged'], False, settings.to_dict(), {})
    omega = _initialize_count_probabilities(data, p, settings.cell_count_prior,
                                           initial_count_probabilities)
    stats = _expectation(data, p, alpha, omega)
    trace = [stats.log_likelihood]
    converged = False
    for _ in range(max_iterations):
        p_new = (data.weights@stats.expected_cells)/float(data.weights@data.sizes)
        p_new /= p_new.sum()
        alpha_new = alpha.copy()
        if types > 1 and settings.learn_rna_yields:
            read_totals = data.weights@stats.expected_reads
            objective = lambda free: _yield_q_negative(free, stats, read_totals)
            old_q = objective(alpha[:-1])[0]
            optimum = minimize(objective, alpha[:-1], jac=True, method="L-BFGS-B",
                               bounds=[(-log_yield_bound, log_yield_bound)]*(types-1),
                               options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500})
            if np.all(np.isfinite(optimum.x)) and optimum.fun <= old_q:
                alpha_new = np.r_[optimum.x, 0.]
        omega_new = None
        omega_change = 0.
        if omega is not None:
            size = next(iter(data.states))
            omega_new = {size: data.weights@np.asarray(stats.posterior_by_pool)/data.weights.sum()}
            omega_change = float(np.max(np.abs(omega_new[size]-omega[size])))
        new_stats = _expectation(data, p_new, alpha_new, omega_new)
        change = new_stats.log_likelihood-trace[-1]
        if change < -1e-10*(1+abs(trace[-1])):
            raise FloatingPointError("Observed pool likelihood decreased after EM update")
        parameter_change = max(float(np.max(np.abs(p_new-p))), float(np.max(np.abs(alpha_new-alpha))), omega_change)
        p, alpha, stats, omega = p_new, alpha_new, new_stats, omega_new
        trace.append(stats.log_likelihood)
        if abs(change) <= tolerance*(1+abs(trace[-1])) and parameter_change <= np.sqrt(tolerance):
            converged = True
            break
    at_bound = bool(np.any(np.abs(alpha[:-1]) >= log_yield_bound-1e-6))
    return PoolEMResult(p.copy(), np.exp(alpha), tuple(trace), len(trace)-1,
                        converged, at_bound, settings.to_dict(),
                        {} if omega is None else {m: v.copy() for m, v in omega.items()})
