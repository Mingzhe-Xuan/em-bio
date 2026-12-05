"""Optional cell-specific RNA-load layer with an explicitly supplied calibration.

Each cell has a type k and a discrete positive load u. Mean yields a_k are
tied across load classes. The calibration distribution is not learned here.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from .em import PoolEMResult, _compositions, _count_prior, _parameters, _prepare
from .settings import CellPoolSettings


@dataclass(frozen=True)
class DiscreteCellLoads:
    relative_loads: tuple
    probabilities: tuple

    def validate(self, types):
        if len(self.relative_loads) != types or len(self.probabilities) != types:
            raise ValueError("Load calibration must have one distribution per cell type")
        for loads, probs in zip(self.relative_loads, self.probabilities):
            u, rho = np.asarray(loads, dtype=float), np.asarray(probs, dtype=float)
            if (u.ndim != 1 or not len(u) or rho.shape != u.shape
                    or not np.isfinite(u).all() or not np.isfinite(rho).all()
                    or np.any(u <= 0) or np.any(rho <= 0)
                    or not np.isclose(rho.sum(), 1., atol=1e-12, rtol=0)
                    or not np.isclose(rho@u, 1., atol=1e-10, rtol=0)):
                raise ValueError("Each positive load calibration needs probabilities summing to one and mean load one")
        return self

    def to_dict(self):
        return {'relative_loads': [list(map(float,v)) for v in self.relative_loads],
                'probabilities': [list(map(float,v)) for v in self.probabilities],
                'scope': 'Supplied calibration, not estimated from the analyzed pools.'}


@dataclass(frozen=True)
class LoadSupport:
    fine_counts: np.ndarray
    type_counts: np.ndarray
    rna_loads: np.ndarray
    log_load_prior: np.ndarray
    type_states: np.ndarray
    type_state_indices: np.ndarray


@dataclass(frozen=True)
class LoadEStep:
    log_likelihood: float
    expected_cells: np.ndarray
    expected_reads: np.ndarray
    supports: dict
    depth_exposure_by_size: dict
    posterior_by_pool: tuple
    coarse_posterior_by_pool: tuple


@dataclass(frozen=True)
class CellLoadEMResult(PoolEMResult):
    load_distribution: dict


def _load_support(size, distribution, types, max_states):
    parent = np.repeat(np.arange(types), [len(v) for v in distribution.relative_loads])
    u = np.concatenate(distribution.relative_loads)
    rho = np.concatenate(distribution.probabilities)
    fine = _compositions(size, len(parent), max_states)
    group = np.eye(types)[parent]
    counts = fine@group
    masses = (fine*u)@group
    if not np.isfinite(masses).all():
        raise ValueError("Finite aggregate cell loads required")
    log_rho = (gammaln(counts+1).sum(axis=1)-gammaln(fine+1).sum(axis=1)
               + fine@np.log(rho))
    coarse = _compositions(size, types, max_states)
    index = {tuple(n): i for i,n in enumerate(coarse)}
    mapping = np.array([index[tuple(n)] for n in counts])
    return LoadSupport(fine, counts, masses, log_rho, coarse, mapping)


def _initialize(data, distribution, p, setting, supplied, max_states):
    supports = {int(m): _load_support(int(m), distribution, len(p), max_states) for m in np.unique(data.sizes)}
    if setting == 'multinomial':
        if supplied is not None:
            raise ValueError("Custom count law requires unrestricted cell_count_prior")
        return supports, None
    if len(supports) != 1:
        raise NotImplementedError("Unrestricted count prior currently requires one common pool size")
    size, support = next(iter(supports.items()))
    omega = (np.exp(_count_prior(support.type_states, size, p)) if supplied is None
             else np.asarray(supplied, dtype=float))
    if (omega.shape != (len(support.type_states),) or not np.isfinite(omega).all()
            or np.any(omega < 0) or not np.isclose(omega.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("Coarse type-count probabilities must form a simplex")
    return supports, {size: omega.copy()}


def _expectation_load(data, supports, p, alpha, omega):
    cells = np.zeros((len(data.counts), len(p)))
    reads = np.zeros_like(cells)
    exposures = {m: np.zeros(len(s.fine_counts)) for m,s in supports.items()}
    posteriors, coarse_posteriors, cache = [], [], {}
    for m, support in supports.items():
        mass = support.rna_loads*np.exp(alpha)
        gene_mass = mass@data.reference.T
        q = gene_mass/mass.sum(axis=1, keepdims=True)
        if omega is None:
            prior = _count_prior(support.type_counts, m, p)
        else:
            log_omega = np.full(len(support.type_states), -np.inf)
            np.log(omega[m], out=log_omega, where=omega[m]>0)
            prior = log_omega[support.type_state_indices]
        cache[m] = mass, gene_mass, q, prior+support.log_load_prior
    likelihood = 0.
    from scipy.special import xlogy
    for b,(y,m,w) in enumerate(zip(data.counts, data.sizes, data.weights)):
        support = supports[int(m)]
        mass, gene_mass, q, prior = cache[int(m)]
        joint = prior+xlogy(y[None,:], q).sum(axis=1)
        normalizer = logsumexp(joint)
        if not np.isfinite(normalizer):
            raise ValueError("Observed pool has zero probability under every cell-load state")
        gamma = np.exp(joint-normalizer)
        depth = y.sum()
        likelihood += w*(normalizer+gammaln(depth+1)-gammaln(y+1).sum())
        cells[b] = gamma@support.type_counts
        ratio = np.divide(y[None,:], gene_mass, out=np.zeros_like(gene_mass), where=gene_mass>0)
        reads[b] = np.sum(gamma[:,None]*mass*(ratio@data.reference), axis=0)
        exposures[int(m)] += w*depth*gamma
        posteriors.append(gamma)
        coarse_posteriors.append(np.bincount(support.type_state_indices, weights=gamma,
                                             minlength=len(support.type_states)))
    return LoadEStep(float(likelihood), cells, reads, supports, exposures,
                      tuple(posteriors), tuple(coarse_posteriors))


def _negative_load_yield_q(alpha_free, stats, read_totals):
    alpha = np.r_[alpha_free, 0.]
    objective = -float(read_totals@alpha)
    gradient = -read_totals.copy()
    for m,support in stats.supports.items():
        log_load = np.full_like(support.rna_loads, -np.inf)
        np.log(support.rna_loads, out=log_load, where=support.rna_loads>0)
        logits = log_load+alpha
        normalizer = logsumexp(logits, axis=1)
        exposure = stats.depth_exposure_by_size[m]
        objective += float(exposure@normalizer)
        gradient += exposure@np.exp(logits-normalizer[:,None])
    return objective, gradient[:-1]


def _prepare_load(counts, reference, pool_sizes, weights, distribution, settings, max_states):
    settings = (CellPoolSettings(rna_yield_variation='cell_specific') if settings is None else settings).validate()
    if settings.rna_yield_variation != 'cell_specific' or settings.observation_model != 'finite_cells':
        raise ValueError("Cell-load layer requires explicit finite_cells/cell_specific settings")
    if not isinstance(distribution, DiscreteCellLoads):
        raise ValueError("cell_specific requires an explicit DiscreteCellLoads calibration")
    data = _prepare(counts, reference, pool_sizes, weights, max_states, enumerate_states=False)
    distribution.validate(data.reference.shape[1])
    return data, settings


def cell_load_expectation_step(counts, reference, pool_sizes, cell_fractions, log_yields,
                               *, load_distribution, settings=None, weights=None,
                               max_states=50_000, count_probabilities=None):
    data, settings = _prepare_load(counts, reference, pool_sizes, weights, load_distribution, settings, max_states)
    p, alpha = _parameters(data.reference, cell_fractions, log_yields)
    supports, omega = _initialize(data, load_distribution, p, settings.cell_count_prior, count_probabilities, max_states)
    return _expectation_load(data, supports, p, alpha, omega)


def fit_cell_specific_pool_em(counts, reference, pool_sizes, *, load_distribution,
                              weights=None, initial_cell_fractions=None, initial_log_yields=None,
                              max_iterations=2_000, tolerance=1e-10, log_yield_bound=12.,
                              max_states=50_000, settings=None, initial_count_probabilities=None):
    data, settings = _prepare_load(counts, reference, pool_sizes, weights, load_distribution, settings, max_states)
    types = data.reference.shape[1]
    if not isinstance(max_iterations,int) or max_iterations<1 or not 0<tolerance<1:
        raise ValueError("Positive max_iterations and tolerance in (0,1) required")
    if not np.isfinite(log_yield_bound) or not 0<log_yield_bound<=100:
        raise ValueError("log_yield_bound must be in (0,100]")
    p, alpha = _parameters(data.reference,
                          np.full(types,1/types) if initial_cell_fractions is None else initial_cell_fractions,
                          np.zeros(types) if initial_log_yields is None else initial_log_yields)
    if np.any(np.abs(alpha[:-1])>log_yield_bound):
        raise ValueError("Initial relative log yields exceed the explicit bound")
    supports, omega = _initialize(data, load_distribution, p, settings.cell_count_prior,
                                  initial_count_probabilities, max_states)
    stats = _expectation_load(data, supports, p, alpha, omega)
    trace, converged = [stats.log_likelihood], False
    for _ in range(max_iterations):
        p_new = (data.weights@stats.expected_cells)/float(data.weights@data.sizes)
        p_new /= p_new.sum()
        alpha_new = alpha.copy()
        if types>1 and settings.learn_rna_yields:
            read_totals = data.weights@stats.expected_reads
            objective = lambda free: _negative_load_yield_q(free, stats, read_totals)
            old_q = objective(alpha[:-1])[0]
            optimum = minimize(objective, alpha[:-1], jac=True, method='L-BFGS-B',
                               bounds=[(-log_yield_bound,log_yield_bound)]*(types-1),
                               options={'ftol':1e-15,'gtol':1e-10,'maxiter':500})
            if np.isfinite(optimum.x).all() and optimum.fun<=old_q:
                alpha_new = np.r_[optimum.x,0.]
        omega_new, omega_change = None, 0.
        if omega is not None:
            m = next(iter(supports))
            omega_new = {m:data.weights@np.asarray(stats.coarse_posterior_by_pool)/data.weights.sum()}
            omega_change = float(np.max(np.abs(omega_new[m]-omega[m])))
        new_stats = _expectation_load(data, supports, p_new, alpha_new, omega_new)
        difference = new_stats.log_likelihood-trace[-1]
        if difference < -1e-10*(1+abs(trace[-1])):
            raise FloatingPointError("Observed cell-load likelihood decreased after EM update")
        step = max(float(np.max(np.abs(p_new-p))),float(np.max(np.abs(alpha_new-alpha))),omega_change)
        p, alpha, omega, stats = p_new, alpha_new, omega_new, new_stats
        trace.append(stats.log_likelihood)
        if abs(difference)<=tolerance*(1+abs(trace[-1])) and step<=np.sqrt(tolerance):
            converged=True
            break
    return CellLoadEMResult(p.copy(),np.exp(alpha),tuple(trace),len(trace)-1,converged,
                            bool(np.any(np.abs(alpha[:-1])>=log_yield_bound-1e-6)),
                            settings.to_dict(),{} if omega is None else {m:v.copy() for m,v in omega.items()},
                            load_distribution.to_dict())
