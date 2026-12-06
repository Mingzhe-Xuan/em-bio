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
