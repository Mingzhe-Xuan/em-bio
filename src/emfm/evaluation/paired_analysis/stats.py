"""Original macro weights; frozen predictions never imply population CI."""
import numpy as np


def sample_errors(prediction, truth):
    a, b = np.asarray(prediction, float), np.asarray(truth, float)
    if (a.ndim != 2 or a.shape != b.shape or not a.size or not np.isfinite(a).all()
            or not np.isfinite(b).all() or np.any(a < 0) or np.any(b < 0)
            or not np.allclose(a.sum(axis=1), 1, atol=1e-8, rtol=0)
            or not np.allclose(b.sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError('Complete aligned original-target simplex rows required')
    return np.mean((a - b)**2, axis=1)


def macro_weights(groups_by_fold):
    if not groups_by_fold:
        raise ValueError('Every original fold must contain evaluation groups')
    answer = []
    for groups in groups_by_fold:
        g = np.asarray(groups, str)
        if g.ndim != 1 or not len(g) or any(not s for s in g):
            raise ValueError('Nonempty original composition groups required')
        names, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
        answer.append(1. / (len(groups_by_fold) * len(names) * counts[inverse]))
    return answer


def shared_library_clusters(units, libraries):
    """Propagate one physical evaluation library across every reused role."""
    if len(units) != len(libraries) or not len(units) or any(not x for x in units):
        raise ValueError('Explicit evaluation units and global library identities required')
    parent = {str(unit): str(unit) for unit in units}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    seen = {}
    for unit, library in zip(units, libraries):
        unit = str(unit)
        if not library:
            raise ValueError('A real global evaluation library identity is required')
        if library in seen:
            a, b = find(unit), find(seen[library])
            if a != b:
                parent[max(a, b)] = min(a, b)
        else:
            seen[library] = unit
    return [find(str(unit)) for unit in units]


def pair_summary(error_a, error_b, weights, clusters, *, repeats=2000, seed=20261208):
    ea, eb, w = [np.asarray(x, float) for x in (error_a, error_b, weights)]
    c = np.asarray(clusters, str)
    if (ea.ndim != 1 or not len(ea) or eb.shape != ea.shape or w.shape != ea.shape
            or c.shape != ea.shape or any(not x for x in c)
            or not all(np.isfinite(x).all() for x in (ea, eb, w))
            or np.any(ea < 0) or np.any(eb < 0) or np.any(w <= 0)
            or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0)
            or type(repeats) is not int or repeats < 0):
        raise ValueError('Complete paired nonnegative errors, positive unit-sum weights and fixed repeats required')
    def effects(wa):
        ma, mb = float(wa @ ea), float(wa @ eb)
        return {'MSE_a': ma, 'MSE_b': mb, 'RMSE_a': float(np.sqrt(ma)),
                'RMSE_b': float(np.sqrt(mb)), 'delta_MSE': ma - mb,
                'delta_RMSE': float(np.sqrt(ma) - np.sqrt(mb))}
    observed = effects(w)
    names, inverse = np.unique(c, return_inverse=True)
    unit_rows = []
    for unit in names:
        mask = c == unit
        mass = float(w[mask].sum())
        within = np.where(mask, w / mass, 0.)
        remaining = np.where(mask, 0., w)
        influence = effects(remaining / remaining.sum()) if np.any(~mask) else None
        unit_rows.append({'unit': str(unit), 'original_weight': mass,
                          'evaluation_rows': int(mask.sum()), **effects(within),
                          'delete_unit_fixed_predictions': influence})
    sensitivity = {'kind': 'fixed_prediction_cluster_weight_sensitivity',
        'nominal_confidence_interval': False, 'reference_and_calibration_refitted': False,
        'biological_independence_established': False, 'seed': seed,
        'repeats': repeats, 'resampling_clusters': len(names),
        'quantiles': [.025, .975], 'delta_MSE_quantiles': None, 'delta_RMSE_quantiles': None}
    if len(names) >= 2 and repeats:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(repeats):
            multiplicity = rng.multinomial(len(names), np.full(len(names), 1. / len(names)))
            wb = w * multiplicity[inverse]
            draws.append(effects(wb / wb.sum()))
        for key in ('delta_MSE', 'delta_RMSE'):
            sensitivity[key + '_quantiles'] = np.quantile([r[key] for r in draws], [.025, .975]).tolist()
    return {**observed, 'units': unit_rows, 'sensitivity': sensitivity,
            'new_independent_biological_sample_claim': False,
            'sign_convention': 'negative means lower error for a',
            'delete_unit_analysis_refitted': False}
