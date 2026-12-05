"""Distinct-read moments and exact-population two-cell model diagnostics.

Empirical moment estimates can be infeasible. Nothing is clipped or silently
turned into a valid biological estimate. No inference/coverage is implemented.
"""
from dataclasses import dataclass

import numpy as np

from .em import _compositions, _prepare


@dataclass(frozen=True)
class PairMoments:
    first: np.ndarray
    second: np.ndarray
    third: np.ndarray
    reference_condition_number: float


@dataclass(frozen=True)
class PairMomentRecovery:
    cell_fractions: np.ndarray
    count_states: np.ndarray
    count_probabilities: np.ndarray
    relative_rna_yields: np.ndarray | None
    yield_graph_connected: bool
    cycle_log_ratio_residual: float
    passed_population_moment_checks: bool
    violations: tuple[str, ...]


def two_cell_read_moments(counts, reference, pool_sizes=2, *, weights=None) -> PairMoments:
    """Unbiased first three moments of the pool's RNA shares, conditional model.

    Each pool has unit weight by default, not weight proportional to read depth.
    Distinct-read factorial corrections remove multinomial sequencing noise.
    The underlying known-size-pair and fixed-reference assumptions remain.
    """
    data = _prepare(counts, reference, pool_sizes, weights, 50_000)
    if np.any(data.sizes != 2):
        raise ValueError("Moment formula requires known two-cell pools")
    if np.any(data.counts.sum(axis=1) < 3):
        raise ValueError("Three distinct reads per pool are required")
    types = data.reference.shape[1]
    if np.linalg.matrix_rank(data.reference) < types:
        raise ValueError("A full-column-rank fixed reference is required")
    inverse = np.linalg.pinv(data.reference)
    first = np.zeros(types)
    second = np.zeros((types, types))
    third = np.zeros((types, types, types))
    for y, weight in zip(data.counts, data.weights/data.weights.sum()):
        depth = y.sum()
        s1 = inverse@y
        s2 = (inverse*y)@inverse.T
        s3 = np.einsum('g,ig,jg,kg->ijk', y, inverse, inverse, inverse)
        first += weight*s1/depth
        second += weight*(np.outer(s1, s1)-s2)/(depth*(depth-1))
        numerator = (np.einsum('i,j,k->ijk', s1, s1, s1)
                     - np.einsum('i,jk->ijk', s1, s2)
                     - np.einsum('j,ik->ijk', s1, s2)
                     - np.einsum('k,ij->ijk', s1, s2)+2*s3)
        third += weight*numerator/(depth*(depth-1)*(depth-2))
    return PairMoments(first, second, third, float(np.linalg.cond(data.reference)))


def recover_two_cell_parameters(moments: PairMoments, *, tolerance=1e-8) -> PairMomentRecovery:
    """Population identities plus explicit model diagnostics, not a safe CI.

    A connected pair co-occurrence graph identifies all relative yields. Marginal
    cell frequencies can remain identifiable when cross-component yields are not.
    Incompatible/noisy moments retain raw diagnostics instead of being projected.
    """
    first, second, third = map(np.asarray, (moments.first, moments.second, moments.third))
    types = len(first)
    if (first.shape != (types,) or second.shape != (types, types)
            or third.shape != (types, types, types) or types < 1
            or not all(np.isfinite(v).all() for v in (first, second, third))
            or not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("Finite conformable moments and positive tolerance required")
    issues = []
    omega_pair = np.zeros((types, types))
    pair_rna = np.zeros((types, types))
    edge_rows, edge_targets = [], []
    for k in range(types):
        for l in range(k+1, types):
            mass = float(second[k, l])
            if mass < -tolerance:
                issues.append('negative pair moment')
                continue
            if mass <= tolerance:
                continue
            h = float(third[k, k, l]/mass)
            reverse = float(third[k, l, l]/mass)
            if not 0 < h < 1 or abs(h+reverse-1) > tolerance:
                issues.append('pair moments violate two-cell support')
                continue
            omega_pair[k, l] = omega_pair[l, k] = mass/(h*(1-h))
            pair_rna[k, l], pair_rna[l, k] = h, 1-h
            edge = np.zeros(types); edge[k] = 1.; edge[l] = -1.
            edge_rows.append(edge); edge_targets.append(np.log(h/(1-h)))
    pure = first-(omega_pair*pair_rna).sum(axis=1)
    cells = pure+.5*omega_pair.sum(axis=1)
    states = _compositions(2, types, 50_000)
    probabilities = []
    for n in states:
        active = np.flatnonzero(n)
        probabilities.append(pure[active[0]] if len(active)==1 else omega_pair[active[0], active[1]])
    probabilities = np.asarray(probabilities)
    if abs(probabilities.sum()-1) > tolerance or np.min(probabilities) < -tolerance:
        issues.append('infeasible recovered count probabilities')
    for i in range(types):
        for j in range(i+1, types):
            for k in range(j+1, types):
                if abs(third[i, j, k]) > tolerance:
                    issues.append('three types contribute to a two-cell pool')
    connected = types == 1
    residual = 0.
    yields = np.ones(1) if types == 1 else None
    if edge_rows:
        graph = np.asarray(edge_rows)
        targets = np.asarray(edge_targets)
        connected = np.linalg.matrix_rank(graph) == types-1
        log_yields = np.r_[np.linalg.lstsq(graph[:, :-1], targets, rcond=None)[0], 0.]
        residual = float(np.max(np.abs(graph@log_yields-targets)))
        if residual > tolerance:
            issues.append('inconsistent shared-yield graph cycles')
        if connected and residual <= tolerance:
            yields = np.exp(log_yields)
    return PairMomentRecovery(cells, states, probabilities, yields, connected,
                              residual, not issues, tuple(dict.fromkeys(issues)))
