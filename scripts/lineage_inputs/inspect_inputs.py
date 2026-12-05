"""Audit actual clone labels and metadata without reading RNA X."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

from emfm.models.lineage_moments import (LineageMomentSettings, clone_factorial_moments,
                                        estimate_mode, growth_from_observed_totals)


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def audit_larry(inputs, output, plan):
    metadata = pd.read_csv(inputs/'metadata.txt.gz', sep='\t')
    _write(output/'metadata-schema.json', {'rows': len(metadata), 'columns': list(metadata.columns)})
    required = [value for value in plan['columns'].values() if value is not None]
    if not all(name in metadata.columns for name in required):
        raise ValueError('Author metadata field names differ; preserve schema and review plan')
    matrix = mmread(inputs/'clone.mtx.gz').tocsr()
    if matrix.shape[0] != len(metadata) or np.any(matrix.data != 1):
        raise ValueError('Positionally matched binary, nonduplicate clone matrix required')
    membership = np.diff(matrix.indptr)
    summary = {'source': 'larry_invitro', 'matrix_shape': list(matrix.shape), 'nonzeros': int(matrix.nnz),
               'cells_without_clone': int(np.sum(membership == 0)),
               'cells_with_multiple_clone_labels': int(np.sum(membership > 1)),
               'positional_metadata_alignment_only': True, 'RNA_matrix_read': False, 'groups': []}
    pop_column, time_column = plan['columns']['experiment'], plan['columns']['time']
    metadata[time_column] = pd.to_numeric(metadata[time_column], errors='raise')
    for (population, time), frame in metadata.groupby([pop_column, time_column], observed=True, dropna=False):
        counts = np.asarray(matrix[frame.index, :].sum(axis=0)).ravel()
        row = {'experiment': str(population), 'time': float(time), 'cells': len(frame),
               'libraries': sorted(map(str, frame[plan['columns']['library']].unique())),
               'wells': sorted(map(str, frame[plan['columns']['well']].unique())),
               'single_cell_clones': int(np.sum(counts == 1)),
               'max_observed_clone_size': int(counts.max())}
        row.update(clone_factorial_moments(counts[:, None]) if np.any(counts) else
                   {'total_observed_cells': 0, 'positive_clones': 0, 'total_mode': None})
        summary['groups'].append(row)
        pd.DataFrame({'clone_index': np.flatnonzero(counts), 'observed_cells': counts[counts > 0].astype(int)}).to_csv(
            output/('counts-'+str(population).replace('/', '_')+'-'+str(int(time))+'.csv'), index=False)
    controls = []
    check = plan['conditional_net_growth_check']
    if check and not np.any(membership > 1):
        settings = LineageMomentSettings()
        for pop in sorted({row['experiment'] for row in summary['groups']}):
            rows = sorted([r for r in summary['groups'] if r['experiment'] == pop], key=lambda r: r['time'])
            if [r['time'] for r in rows] != check['times']:
                controls.append({'experiment': pop, 'status': 'unexpected_times', 'times': [r['time'] for r in rows]})
                continue
            if any(r['total_observed_cells'] == 0 for r in rows):
                controls.append({'experiment': pop, 'status': 'no_observed_clones_at_a_timepoint'})
                continue
            controls.append({'experiment': pop, 'scope': check['scope'],
                'first_moment_total_control': growth_from_observed_totals(check['times'], check['harvest_fractions'],
                    [r['total_observed_cells'] for r in rows], settings=settings),
                'factorial_moment_check': estimate_mode(check['times'], check['harvest_fractions'],
                    [r['total_mode'] for r in rows], settings=settings)})
    summary['conditional_assumption_checks'] = controls
    summary['effective_capture_calibrated'] = False
    summary['true_mechanism_accuracy_established'] = False
    _write(output/'audit.json', summary)
    return summary


def _read_obs_column(node):
    import h5py
    if isinstance(node, h5py.Dataset):
        value = node[()]
        if node.dtype.kind in ('S', 'O', 'U'):
            value = np.asarray([v.decode() if isinstance(v, bytes) else v for v in value], dtype=object)
        return value
    if node.attrs.get('encoding-type', '') in ('categorical', b'categorical'):
        categories = _read_obs_column(node['categories'])
        codes = node['codes'][()]
        result = np.empty(len(codes), dtype=object); result[:] = None
        observed = codes >= 0
        if np.any(codes[observed] >= len(categories)):
            raise ValueError('Invalid categorical codes')
        result[observed] = categories[codes[observed]]
        return result
    if set(node.keys()) == {'values', 'mask'}:
        values = _read_obs_column(node['values']).astype(object)
        values[node['mask'][()]] = None
        return values
    raise ValueError('Unsupported obs encoding; do not coerce silently')


def audit_chspc(inputs, output, plan):
    import h5py
    with h5py.File(inputs/'cells.h5ad', 'r') as handle:
        obs = handle['obs']
        available = list(obs.keys())
        _write(output/'metadata-schema.json', {'columns': available, 'RNA_matrix_read': False})
        required = list(dict.fromkeys(plan['columns'].values()))
        if not all(name in obs for name in required):
            raise ValueError('Expected author obs fields missing; preserved schema')
        # Deliberately read only the named obs columns, never X/raw/layers.
        metadata = pd.DataFrame({name: _read_obs_column(obs[name]) for name in required})
    if not 0 < len(metadata) <= 1_000_000:
        raise ValueError('Bounded nonempty obs table required')
    c = plan['columns']; clone = metadata[c['clone']]
    assigned = clone.notna() & ~clone.astype(str).isin(plan['missing_clone_labels'])
    metadata[c['time']] = pd.to_numeric(metadata[c['time']], errors='raise')
    groups = []
    for key, frame in metadata.groupby([c['experiment'], c['condition'], c['time']], observed=True, dropna=False):
        included = frame.loc[assigned.loc[frame.index]]
        counts = included[c['clone']].value_counts().to_numpy()
        row = {'experiment': str(key[0]), 'condition': str(key[1]), 'time': float(key[2]),
               'total_profiled_cells': len(frame), 'cells_with_clone': len(included),
               'single_cell_clones': int(np.sum(counts == 1)),
               'max_observed_clone_size': int(counts.max()) if len(counts) else 0}
        row.update(clone_factorial_moments(counts[:, None]) if len(counts) else {'positive_clones': 0, 'total_mode': None})
        groups.append(row)
    clone_sizes = metadata.loc[assigned, c['clone']].value_counts()
    result = {'source': 'chspctrack', 'rows': len(metadata), 'columns': list(metadata.columns),
              'cells_with_clone': int(assigned.sum()), 'cells_without_clone': int((~assigned).sum()),
              'unique_assigned_clones': len(clone_sizes), 'global_single_cell_clones': int(np.sum(clone_sizes == 1)),
              'groups': groups, 'RNA_matrix_read': False, 'no_minimum_clone_size_filter_applied': True,
              'source_assignment_singleton_completeness_not_verified': True,
              'effective_capture_calibrated': False, 'true_mechanism_accuracy_established': False,
              'dynamic_fit_attempted': False}
    _write(output/'audit.json', result)
    return result
