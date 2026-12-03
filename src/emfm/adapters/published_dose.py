"""Explicit published concentration basis, independent of query expression."""

import numpy as np


def validate_dose_prior_spec(spec, width=7):
    if (not isinstance(spec, dict) or spec.get('kind') != 'published-log-dose-hats-v1'
            or spec.get('dose_unit') != 'nM' or spec.get('numeric_residual_width') != 3
            or spec.get('outside_published_support') != 'endpoint-clipping'):
        raise ValueError('Explicit published log-dose spec in nM required')
    knots = np.asarray(spec.get('knots', []), dtype=float)
    if (knots.ndim != 1 or len(knots) != 4 or width != 3 + len(knots)
            or not np.isfinite(knots).all() or knots[0] != 0 or np.any(np.diff(knots) <= 0)):
        raise ValueError('Four finite strictly increasing published dose knots starting at zero required')
    return knots


def published_dose_weights(doses, spec):
    knots = validate_dose_prior_spec(spec)
    doses = np.asarray(doses, dtype=float)
    if doses.ndim != 1 or not np.isfinite(doses).all() or np.any(doses < 0):
        raise ValueError('Finite nonnegative one-dimensional physical nM doses required')
    coordinates = np.log1p(doses)
    anchors = np.log1p(knots)
    return np.column_stack([np.interp(coordinates, anchors, row) for row in np.eye(len(knots))])


def require_panobinostat_task(prep, completed, tasks, doses):
    allowed = {f'S1030_{line}': line for line in ('A549', 'MCF7', 'K562')}
    if (not tasks or any(task not in allowed for task in tasks)
            or prep.get('data_sha256') != '603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a'):
        raise ValueError('Verified SciPlex3 S1030 Panobinostat tasks required')
    for task in tasks:
        for dose in doses:
            rows = [r for r in completed['splits'] if r['drug'] == task and r['outer_dose'] == dose]
            if (len(rows) != 2 or {r['stage'] for r in rows} != {'inner', 'outer'}
                    or any(r.get('catalog_number') != 'S1030' or r.get('dose_unit') != 'nM'
                           or r.get('time_h') != 24 or r.get('cell_line') != allowed[task] for r in rows)):
                raise ValueError('Exact source catalog/cell line/time and verified physical nM units required')
