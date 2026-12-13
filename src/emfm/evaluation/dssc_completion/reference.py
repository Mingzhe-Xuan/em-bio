"""Whole-reference removal and complete original-unit summaries."""
from itertools import product

import numpy as np
from scipy import sparse


def remove_reference(source, types, groups, *, donor, allowed, omitted, kinds):
    """Drop actual source cells belonging to one donor, keeping the gene axis."""
    source = sparse.csr_matrix(source, dtype=float)
    types = np.asarray(types)
    groups = np.asarray(groups, dtype=str)
    allowed = tuple(map(str, allowed))
    if (types.ndim != 1 or source.shape[0] != len(types) or groups.shape != types.shape
            or not np.isfinite(source.data).all() or np.any(source.data < 0)
            or len(set(allowed)) != len(allowed) or str(donor) in allowed
            or set(groups) != set(allowed) or not np.array_equal(np.unique(types), np.arange(kinds))):
        raise ValueError('Exact original source axes and whole-query-donor exclusion required')
    if str(omitted) != str(donor) and str(omitted) not in allowed:
        raise ValueError('Omitted identity must be an actual original donor')
    keep = groups != str(omitted)
    retained = tuple(d for d in allowed if d != str(omitted))
    if len(retained) < 2:
        raise ValueError('At least two actual source donors required')
    reduced = source[keep].copy()
    t, g = types[keep].copy(), groups[keep].copy()
    mass = np.asarray(reduced.sum(axis=1)).ravel()
    if any(not np.any((g == d) & (t == k) & (mass > 0)) for d, k in product(retained, range(kinds))):
        raise ValueError('Each retained donor needs positive support for every original type')
    return reduced, t, g, {'source_donors': list(retained), 'donor': str(donor),
                           'omitted_reference': str(omitted), 'removed_cells': int((~keep).sum()),
                           'original_source_cells': len(types), 'retained_source_cells': len(t),
                           'gene_axis_unchanged': True}


def _checked(row, truth):
    t = np.asarray(row['truth'], float)
    if not np.array_equal(t, truth):
        raise ValueError('Original truth must remain unchanged for every planned fit')
    if row.get('prediction') is None:
        if row.get('MSE') is not None:
            raise ValueError('Missing prediction cannot have a numerical error')
        return None
    q = np.asarray(row['prediction'], float)
    if (q.shape != truth.shape or not np.array_equal(t, truth) or not np.isfinite(q).all()
            or np.any(q < 0) or abs(q.sum()-1) > 1e-8):
        raise ValueError('Original truth and finite type-RNA simplex required')
    error = float(np.mean((q-truth)**2))
    if row.get('MSE') is None or abs(error-row['MSE']) > 1e-12:
        raise ValueError('Saved absolute MSE replay failed')
    return error


def deletion_summary(anchors, refits, donors, conditions, initializations):
    """Return absolute errors for both deletion estimands, retaining failures."""
    donors, conditions, initializations = tuple(donors), tuple(conditions), tuple(initializations)
    if any(len(set(x)) != len(x) or not x for x in [donors, conditions, initializations]):
        raise ValueError('Unique complete declared axes required')
    original = {}
    for row in anchors:
        key = row['donor'], row['condition'], row['initialization']
        if key in original:
            raise ValueError('Duplicate original anchor')
        original[key] = row
    if set(original) != set(product(donors, conditions, initializations)):
        raise ValueError('Every original anchor and initialization required')
    fitted = {}
    for row in refits:
        key = row['omitted'], row['donor'], row['condition'], row['initialization']
        if key in fitted:
            raise ValueError('Duplicate reference refit')
        fitted[key] = row
    expected = {(o, d, c, i) for o, d, c, i in product(donors, donors, conditions, initializations) if o != d}
    if set(fitted) != expected:
        raise ValueError('Every planned refit, including failed fits, required')
    for d, c in product(donors, conditions):
        truth = np.asarray(original[d, c, initializations[0]]['truth'], float)
        if not np.isfinite(truth).all() or np.any(truth < 0) or abs(truth.sum()-1) > 1e-8:
            raise ValueError('Original truth must be a type-RNA simplex')
        for i in initializations:
            if _checked(original[d, c, i], truth) is None:
                raise ValueError('Original completed anchors must remain available')
    rows = []
    for omitted, seed in product(donors, initializations):
        for scope in ['fixed-query', 'changing-cohort']:
            selected = donors if scope == 'fixed-query' else tuple(d for d in donors if d != omitted)
            errors, stationary = [], 0
            for donor, condition in product(selected, conditions):
                anchor = original[donor, condition, seed]
                row = anchor if donor == omitted else fitted[omitted, donor, condition, seed]
                errors.append(_checked(row, np.asarray(anchor['truth'], float)))
                stationary += int(row.get('native_stopped', False))
            complete = all(e is not None for e in errors)
            mse = float(np.mean(errors)) if complete else None
            rows.append({'omitted': omitted, 'scope': scope, 'initialization': seed,
                         'complete': complete, 'MSE': mse, 'RMSE': float(np.sqrt(mse)) if complete else None,
                         'query_donors': len(selected), 'queries': len(errors), 'native_stopped_queries': stationary})
    aggregate = []
    for omitted, scope in product(donors, ['fixed-query', 'changing-cohort']):
        parts = [r for r in rows if r['omitted'] == omitted and r['scope'] == scope]
        complete = all(r['complete'] for r in parts)
        values = [r['RMSE'] for r in parts] if complete else []
        aggregate.append({'omitted': omitted, 'scope': scope, 'complete': complete,
                          'initializations': len(parts),
                          'mean_RMSE': float(np.mean(values)) if complete else None,
                          'sd_RMSE': float(np.std(values, ddof=1)) if complete and len(values) > 1 else None})
    return {'initialization_errors': rows, 'absolute_errors': aggregate,
            'expected_reference_deletions': len(donors), 'expected_refit_records': len(expected),
            'all_predictions_complete': all(r['complete'] for r in rows),
            'successful_subset_scores_produced': False, 'original_queries_and_truth_unchanged': True}
