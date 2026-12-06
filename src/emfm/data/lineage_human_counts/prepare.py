"""Global alias folds, early-only domains and saved cell-level nested masks."""
import hashlib
import json

import numpy as np
import pandas as pd


def prepare_tasks(metadata, plan, columns):
    c, exp, condition, time, state = [columns[key] for key in ('clone', 'experiment', 'condition', 'time', 'state')]
    raw, well = plan['raw_clone_column'], plan['raw_well_column']
    if (not 0 < len(metadata) <= 1_000_000 or not all(name in metadata for name in (c, exp, condition, time, state, raw, well))
            or not np.array_equal(metadata.index.to_numpy(), np.arange(len(metadata)))):
        raise ValueError('Complete seven-field metadata in original positional order required')
    minimum, replicates, levels = plan['minimum_observed_early'], plan['mask_replicates'], plan['keep_probabilities']
    if (type(minimum) is not int or minimum < 1 or type(replicates) is not int or not 1 <= replicates <= 10
            or not levels or levels[0] != 1 or not all(0 < p <= 1 for p in levels) or any(a <= b for a, b in zip(levels, levels[1:]))):
        raise ValueError('Positive count threshold, bounded masks and strictly decreasing known levels required')
    if plan['raw_missing_treatment'] not in ('exclude_and_report', 'fail_if_any'):
        raise ValueError('Explicit raw missing-label treatment required')
    valid = metadata[raw].notna() | metadata[well].notna()
    if plan['raw_missing_treatment'] == 'fail_if_any' and not valid.all():
        raise ValueError('Raw unassigned cells present under fail policy')
    if metadata.loc[valid, [c, exp, condition, time, state]].isna().any().any():
        raise ValueError('Raw-assigned rows require complete task metadata')
    included = metadata.loc[valid]
    identity = included.groupby(c, observed=True)[[exp, condition]].nunique(dropna=False)
    if (identity > 1).any().any():
        raise ValueError('Composite identifiers crossing experiments or conditions require review')
    labels = sorted(map(str, included[c].unique()))
    label_index = {name: i for i, name in enumerate(labels)}
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        left, right = find(a), find(b)
        if left != right:
            parent[max(left, right)] = min(left, right)

    label_keys = {}
    for label, experiment, raw_id, well_id in included[[c, exp, raw, well]].itertuples(index=False, name=None):
        key = ('label', str(experiment), str(label))
        label_keys[str(label)] = key
        find(key)
        if pd.notna(raw_id):
            union(key, ('raw', str(experiment), str(raw_id)))
        if pd.notna(well_id):
            union(key, ('well', str(experiment), str(well_id)))
    roots = [json.dumps(find(label_keys[label]), separators=(',', ':')) for label in labels]
    root_names = sorted(set(roots))
    root_index = {name: i for i, name in enumerate(root_names)}
    group_id = np.asarray([root_index[name] for name in roots], dtype=np.int64)
    cutoffs = plan['fold_cutoffs']
    if len(cutoffs) != 2 or not 0 < cutoffs[0] < cutoffs[1] < 1:
        raise ValueError('Ordered three-role hash cutoffs required')
    group_folds = []
    for name in root_names:
        digest = hashlib.sha256((str(plan['fold_seed']) + '|' + name).encode()).digest()
        value = int.from_bytes(digest[:8], 'big') / 2**64
        group_folds.append(0 if value < cutoffs[0] else 1 if value < cutoffs[1] else 2)
    folds = np.asarray(group_folds, dtype=np.int64)[group_id]
    clone_columns = np.full(len(metadata), -1, dtype=np.int64)
    clone_columns[valid.to_numpy()] = included[c].astype(str).map(label_index).to_numpy(dtype=np.int64)
    vocabulary = plan['state_vocabulary']
    if len(set(vocabulary)) != len(vocabulary) or not set(map(str, included[state].unique())).issubset(vocabulary):
        raise ValueError('Predeclared complete state vocabulary required')
    state_index = {name: i for i, name in enumerate(vocabulary)}
    state_codes = np.full(len(metadata), -1, dtype=np.int64)
    state_codes[valid.to_numpy()] = included[state].astype(str).map(state_index).to_numpy(dtype=np.int64)
    uniforms = np.stack([np.random.default_rng(np.random.SeedSequence([plan['mask_seed'], r])).random(len(metadata)) for r in range(replicates)])
    known = ~metadata[condition].astype('string').isin(plan['unknown_condition_labels'])
    if plan['condition_policy'] == 'known_only':
        selected_rows = valid & known
    elif plan['condition_policy'] == 'include_unknown_as_separate_stratum':
        selected_rows = valid
    else:
        raise ValueError('Explicit condition policy required')
    tasks, inventory, skipped = {}, [], []
    for key, frame in metadata.loc[selected_rows].groupby([exp, condition], observed=True, dropna=False):
        times = sorted(frame[time].unique())
        for early_time, late_time in zip(times, times[1:]):
            if float(early_time) != int(early_time) or float(late_time) != int(late_time):
                raise ValueError('Exact integer author sampling days required')
            task = 'exp' + str(key[0]) + '--media' + str(key[1]) + '--d' + str(int(early_time)) + 'to' + str(int(late_time))
            if any(value in task for value in ('/', '\\')):
                raise ValueError('Literal task identifier required')
            positions = frame.index[frame[time] == early_time].to_numpy(dtype=np.int64)
            base = np.bincount(clone_columns[positions], minlength=len(labels)).astype(np.int64)
            source_count = int((base >= minimum).sum())
            if source_count < plan['minimum_source_clones']:
                skipped.append({'task_id': task, 'source_clones': source_count, 'reason': 'early_only_capacity_below_predeclared_minimum'})
                continue
            # Late outcomes are requested only after early-only domain selection.
            late_frame = frame.loc[frame[time] == late_time]
            if plan['late_state_selector'] is not None:
                late_frame = late_frame.loc[late_frame[state].isin(plan['late_state_selector'])]
            late = np.bincount(clone_columns[late_frame.index.to_numpy(dtype=np.int64)], minlength=len(labels)).astype(np.int64)
            masked = np.empty((replicates, len(levels), len(labels)), dtype=np.int64)
            for r in range(replicates):
                for j, probability in enumerate(levels):
                    retained = positions[uniforms[r, positions] < probability]
                    masked[r, j] = np.bincount(clone_columns[retained], minlength=len(labels))
            readiness = []
            for role in range(3):
                source_n = int(((folds == role) & (base >= minimum)).sum())
                sizes = [int(((folds == role) & (masked[r, j] >= minimum)).sum())
                         for j in range(len(levels)) for r in range(1 if levels[j] == 1 else replicates)]
                readiness.append({'role': ('train', 'validation', 'test')[role], 'source_clones': source_n,
                                  'eligible_mask_sizes': sizes, 'minimum_mask_size': min(sizes)})
            ready = all(row['minimum_mask_size'] >= plan['minimum_mask_cohort'] for row in readiness)
            record = {'task_id': task, 'experiment': str(key[0]), 'condition': str(key[1]),
                      'early_time': int(early_time), 'late_time': int(late_time), 'source_clones': source_count,
                      'source_cells': len(positions), 'readiness': readiness, 'ready_for_study': ready}
            inventory.append(record)
            tasks[task] = {'base_observed_early': base, 'observed_late': late, 'global_clone_fold': folds.copy(),
                           'global_alias_group': group_id.copy(), 'masked_observed_early': masked,
                           'early_cell_positions': positions, 'early_cell_clone_columns': clone_columns[positions],
                           'early_cell_state_codes': state_codes[positions], 'cell_keep_uniforms': uniforms[:, positions]}
    catalog = {'global_clone_labels': labels, 'global_alias_roots': roots, 'state_vocabulary': vocabulary}
    scored_columns = np.unique(np.concatenate([np.flatnonzero(array['base_observed_early'] >= minimum) for array in tasks.values()])) if tasks else np.array([], dtype=np.int64)
    summary = {'rows': len(metadata), 'raw_unassigned_cells_excluded': int((~valid).sum()),
               'raw_assigned_unknown_condition_cells': int((valid & ~known).sum()),
               'global_clone_labels': len(labels), 'global_alias_groups': len(root_names),
               'alias_groups_with_multiple_labels': int((np.bincount(group_id) > 1).sum()),
               'scored_alias_groups_with_multiple_labels': int((np.bincount(group_id[scored_columns]) > 1).sum()),
               'task_ids': list(tasks), 'tasks': inventory, 'skipped_early_only_capacity': skipped,
               'all_ready_for_study': bool(inventory) and all(row['ready_for_study'] for row in inventory),
               'future_outcomes_used_for_domain_selection': False, 'RNA_read': False,
               'complete_physical_clone_catalog_established': False}
    return tasks, summary, catalog
