"""Audit identifier semantics without silently repairing or filtering labels."""
import re


def audit_catalog(metadata, columns, missing_labels, candidate_patterns, *, max_examples=20):
    required = [columns[key] for key in ('clone', 'experiment', 'condition', 'time', 'state')]
    if not 0 < len(metadata) <= 1_000_000 or not all(name in metadata for name in required):
        raise ValueError('Bounded complete author field schema required')
    if type(max_examples) is not int or not 1 <= max_examples <= 100:
        raise ValueError('Explicit bounded identifier examples required')
    patterns = [re.compile(pattern) for pattern in candidate_patterns]
    clone = metadata[columns['clone']]
    labels = clone.astype('string')
    assigned = clone.notna() & ~labels.isin(missing_labels)
    included = metadata.loc[assigned]
    sizes = included[columns['clone']].value_counts()
    examples = []
    for label, size in sizes.head(max_examples).items():
        frame = included.loc[included[columns['clone']] == label]
        examples.append({'label': str(label), 'cells': int(size),
                         'experiments': sorted(map(str, frame[columns['experiment']].unique())),
                         'conditions': sorted(map(str, frame[columns['condition']].unique())),
                         'times': sorted(float(t) for t in frame[columns['time']].unique())})
    candidates = []
    for pattern in patterns:
        matched = labels.str.contains(pattern, na=False)
        values = clone.loc[matched].value_counts()
        candidates.append({'pattern': pattern.pattern, 'cells': int(matched.sum()), 'labels': len(values),
                           'examples': [{'label': str(k), 'cells': int(v)} for k, v in values.head(max_examples).items()]})
    experiment_counts = included.groupby(columns['clone'], observed=True)[columns['experiment']].nunique(dropna=False)
    condition_counts = included.groupby(columns['clone'], observed=True)[columns['condition']].nunique(dropna=False)
    shared_experiment = experiment_counts.index[experiment_counts > 1]
    shared_condition = condition_counts.index[condition_counts > 1]
    conditions, capacity = [], []
    for condition, frame in metadata.groupby(columns['condition'], observed=True, dropna=False):
        count = frame[columns['clone']].value_counts()
        conditions.append({'condition': str(condition), 'cells': len(frame), 'clone_labels': len(count),
                           'top_labels': [{'label': str(k), 'cells': int(v)} for k, v in count.head(5).items()]})
    for key, frame in metadata.groupby([columns['experiment'], columns['condition'], columns['time']], observed=True, dropna=False):
        count = frame.loc[assigned.loc[frame.index], columns['clone']].value_counts()
        capacity.append({'experiment': str(key[0]), 'condition': str(key[1]), 'time': float(key[2]),
                         'clones_at_least_two': int((count >= 2).sum()), 'clones_at_least_five': int((count >= 5).sum())})
    return {'rows': len(metadata), 'unique_clone_labels': int(clone.nunique(dropna=False)),
            'author_missing_cells': int((~assigned).sum()), 'assigned_clones': len(sizes),
            'minimum_global_clone_size': int(sizes.min()) if len(sizes) else None,
            'global_singletons': int((sizes == 1).sum()),
            'global_size_histogram_1_to_10': {str(k): int((sizes == k).sum()) for k in range(1, 11)},
            'top_clone_labels': examples, 'candidate_unassigned_patterns': candidates,
            'clone_labels_in_multiple_experiments': len(shared_experiment),
            'multiple_experiment_examples': list(map(str, shared_experiment[:max_examples])),
            'clone_labels_in_multiple_conditions': len(shared_condition),
            'multiple_condition_examples': list(map(str, shared_condition[:max_examples])),
            'condition_groups': conditions, 'early_only_capacity': capacity,
            'state_labels': sorted(map(str, metadata[columns['state']].unique())),
            'filters_applied': False, 'candidate_patterns_are_verified_missing_labels': False,
            'all_seeded_wells_verified': False, 'RNA_read': False}


def audit_raw_assignment(metadata, *, composite='clone_exp_id', raw_clone='clone_id', raw_well='well_id', prefix='nan_', group_columns=()):
    if not all(name in metadata for name in (composite, raw_clone, raw_well)):
        raise ValueError('Raw clone, well and composite fields required')
    has_clone, has_well = metadata[raw_clone].notna(), metadata[raw_well].notna()
    has_either = has_clone | has_well
    composite_prefix = metadata[composite].astype('string').str.startswith(prefix, na=False)
    if any(name not in metadata for name in group_columns) or not metadata.index.is_unique:
        raise ValueError('Known group fields and unique positional rows required')
    groups = []
    if group_columns:
        for key, frame in metadata.groupby(list(group_columns), observed=True, dropna=False):
            values = key if isinstance(key, tuple) else (key,)
            groups.append({'group': {name: str(value) for name, value in zip(group_columns, values)},
                           'cells': len(frame), 'raw_assignment_present': int(has_either.loc[frame.index].sum()),
                           'raw_assignment_absent': int((~has_either.loc[frame.index]).sum())})
    return {'rows': len(metadata), 'raw_clone_nonmissing': int(has_clone.sum()), 'raw_well_nonmissing': int(has_well.sum()),
            'raw_assignment_present': int(has_either.sum()), 'raw_assignment_absent': int((~has_either).sum()),
            'composite_prefix': prefix, 'composite_prefix_cells': int(composite_prefix.sum()),
            'prefix_and_no_raw_assignment': int((composite_prefix & ~has_either).sum()),
            'prefix_despite_raw_assignment': int((composite_prefix & has_either).sum()),
            'no_prefix_but_no_raw_assignment': int((~composite_prefix & ~has_either).sum()),
            'prefix_exactly_matches_raw_absence': bool((composite_prefix == ~has_either).all()),
            'group_columns': list(group_columns), 'groups': groups, 'filters_applied': False}
