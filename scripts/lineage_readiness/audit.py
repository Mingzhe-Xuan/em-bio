"""Real-input eligibility checks; no rate fit and no expression matrix."""
from collections import Counter
import itertools
import re
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


def library_partition(value, rules):
    matches = [rule['id'] for rule in rules if re.search(rule['regex'], str(value))]
    if len(matches) > 1:
        raise ValueError('Overlapping library-name rules require explicit review')
    return matches[0] if matches else 'unassigned-library'


def rank_summary(G, tolerance):
    values = np.linalg.svd(G, compute_uv=False)
    largest = float(values[0]) if len(values) else 0.
    rank = int(np.sum(values > tolerance*largest)) if largest else 0
    return {'dimension': G.shape[0], 'rank': rank, 'singular_values': values.tolist(),
            'full_rank': rank == G.shape[0] and rank > 0,
            'condition_if_full_rank': float(values[0]/values[-1]) if rank == G.shape[0] and rank > 0 else None,
            'minimum_eigenvalue': float(np.linalg.eigvalsh(G).min()) if len(G) else None}


def audit_larry_readiness(inputs, plan):
    metadata = pd.read_csv(inputs/'metadata.txt.gz', sep='\t')
    required = ['Library', 'Time point', 'Starting population', 'Well', 'Cell type annotation']
    if not set(required).issubset(metadata.columns):
        raise ValueError('Expected author fields required')
    clone_matrix = mmread(inputs/'clone.mtx.gz').tocsr()
    if clone_matrix.shape[0] != len(metadata) or np.any(clone_matrix.data != 1):
        raise ValueError('Aligned binary clone matrix required')
    membership = np.diff(clone_matrix.indptr)
    clone_sizes = np.asarray(clone_matrix.sum(axis=0)).ravel()
    metadata = metadata.copy()
    metadata['partition'] = [library_partition(v, plan['cohort_rules']) for v in metadata['Library']]
    metadata['Time point'] = pd.to_numeric(metadata['Time point'], errors='raise')
    metadata['Well'] = pd.to_numeric(metadata['Well'], errors='raise')
    state_column = metadata['Cell type annotation']
    missing = state_column.isna() | state_column.astype(str).str.strip().eq('')
    states = sorted(map(str, state_column[~missing].unique()))
    if not states or len(states) > 256:
        raise ValueError('Bounded nonempty annotation basis required')
    codes = pd.Categorical(state_column.astype(str), categories=states).codes
    globally_labeled = np.array([np.any((codes == i)&(membership == 1)&~missing.to_numpy()) for i in range(len(states))])
    libraries = []
    for key, frame in metadata.groupby(['Library', 'partition', 'Starting population', 'Time point', 'Well'], dropna=False, observed=True):
        indices = frame.index.to_numpy()
        libraries.append({'library': str(key[0]), 'partition': str(key[1]), 'population': str(key[2]),
                          'time': float(key[3]), 'well': float(key[4]), 'cells': len(frame),
                          'clone_labeled_cells': int(np.sum(membership[indices] == 1)),
                          'multiple_clone_cells': int(np.sum(membership[indices] > 1)),
                          'missing_annotations': int(np.sum(missing.iloc[indices])),
                          'missing_annotations_on_clone_cells': int(np.sum(missing.iloc[indices].to_numpy()&(membership[indices] > 0)))})
    groups = []; counts_by_key = {}; rows_by_key = {}
    for key, frame in metadata.groupby(['partition', 'Starting population', 'Time point', 'Well'], dropna=False, observed=True):
        indices = frame.index.to_numpy(); selected = clone_matrix[indices]
        sizes = np.asarray(selected.sum(axis=0)).ravel()
        item = {'partition': str(key[0]), 'population': str(key[1]), 'time': float(key[2]), 'well': float(key[3]),
                'cells': len(frame), 'clone_labeled_cells': int(np.sum(membership[indices] == 1)),
                'positive_clones': int(np.sum(sizes > 0)), 'at_this_group_singletons': int(np.sum(sizes == 1)),
                'missing_annotations': int(np.sum(missing.iloc[indices])),
                'missing_annotations_on_clone_cells': int(np.sum(missing.iloc[indices].to_numpy()&(membership[indices] > 0))),
                'multiple_clone_cells': int(np.sum(membership[indices] > 1)),
                'libraries': sorted(map(str, frame['Library'].unique())),
                'conditional_random_split_and_pooling_verified': False}
        if item['missing_annotations_on_clone_cells'] or item['multiple_clone_cells']:
            item['state_pair_status'] = 'blocked_by_missing_or_multiple_assignment'
        else:
            observed_label = codes[indices] >= 0
            indicator = sparse.csr_matrix((np.ones(np.sum(observed_label)),
                (np.flatnonzero(observed_label), codes[indices][observed_label])), shape=(len(indices), len(states)))
            counts = (selected.T@indicator).toarray()
            G = counts.T@counts-np.diag(counts.sum(axis=0))
            active = np.flatnonzero(counts.sum(axis=0))
            pair_weights = counts.sum(axis=1)*(counts.sum(axis=1)-1)
            total_pairs = float(pair_weights.sum())
            item.update({'state_pair_status': 'conditional_rank_diagnostic_only',
                         'observed_author_states': [states[i] for i in active],
                         'state_cell_counts': {state: int(counts[:, i].sum()) for i, state in enumerate(states)},
                         'full_author_basis_gram': rank_summary(G, plan['rank_relative_tolerance']),
                         'global_clone_labeled_basis_gram': rank_summary(G[np.ix_(globally_labeled, globally_labeled)], plan['rank_relative_tolerance']),
                         'early_observed_subspace_gram': rank_summary(G[np.ix_(active, active)], plan['rank_relative_tolerance']),
                         'early_distinct_cell_pairs': total_pairs,
                         'clones_with_two_or_more_observed_cells': int(np.sum(counts.sum(axis=1) >= 2)),
                         'maximum_clone_fraction_of_pairs': float(pair_weights.max()/total_pairs) if total_pairs else None,
                         'pair_weight_effective_clones': float(total_pairs**2/np.sum(pair_weights**2)) if total_pairs else None,
                         'subspace_is_closed_dynamics_verified': False})
            counts_by_key[key] = counts
        groups.append(item); rows_by_key[key] = item
    pairs = []
    for early_key, late_key in itertools.product(counts_by_key, repeat=2):
        if early_key[:2] != late_key[:2] or [early_key[2], late_key[2]] not in plan['pair_times']:
            continue
        if not ((early_key[3] == 0 and late_key[3] in (1, 2)) or (early_key[3] == late_key[3] and early_key[3] in (1, 2))):
            continue
        early, late = counts_by_key[early_key], counts_by_key[late_key]
        H = late.T@early
        active = early.sum(axis=0) > 0
        pair = {'partition': str(early_key[0]), 'population': str(early_key[1]),
                'early_time': float(early_key[2]), 'late_time': float(late_key[2]),
                'early_well': float(early_key[3]), 'late_well': float(late_key[3]),
                'early_positive_clones': int(np.count_nonzero(early.sum(axis=1))),
                'shared_positive_clones': int(np.count_nonzero((early.sum(axis=1) > 0)&(late.sum(axis=1) > 0))),
                'cross_pair_total': float(H.sum()),
                'early_full_basis_rank': rows_by_key[early_key]['full_author_basis_gram']['rank'],
                'full_author_basis_dimension': len(states),
                'late_observed_cells_outside_early_state_basis': int(late[:, ~active].sum()),
                'early_author_states': [state for state, included in zip(states, active) if included],
                'path_identity_verified': False, 'dynamic_fit_attempted': False}
        pairs.append(pair)
    partition_clones = {}
    for key, frame in metadata.groupby('partition', observed=True):
        partition_clones[str(key)] = np.asarray(clone_matrix[frame.index].sum(axis=0)).ravel() > 0
    overlap = [{'first': a, 'second': b, 'shared_released_clone_columns': int(np.sum(partition_clones[a]&partition_clones[b])),
                'shared_ancestry_or_barcode_collision_resolved': False}
               for a, b in itertools.combinations(sorted(partition_clones), 2)]
    return {'rows': len(metadata), 'clone_columns': clone_matrix.shape[1], 'nonzeros': int(clone_matrix.nnz),
            'RNA_matrix_read': False, 'dynamic_fit_attempted': False, 'true_rate_accuracy_established': False,
            'metadata_alignment': 'author positional order only', 'author_states': states,
            'global_clone_labeled_state_basis': [state for state, included in zip(states, globally_labeled) if included],
            'missing_annotations': int(missing.sum()), 'cells_without_clone': int(np.sum(membership == 0)),
            'missing_annotations_on_clone_cells': int(np.sum(missing.to_numpy()&(membership > 0))),
            'cells_with_multiple_clone_labels': int(np.sum(membership > 1)),
            'global_zero_columns': int(np.sum(clone_sizes == 0)), 'global_observed_singletons': int(np.sum(clone_sizes == 1)),
            'minimum_positive_released_clone_size': int(clone_sizes[clone_sizes > 0].min()) if np.any(clone_sizes) else None,
            'global_released_clone_size_histogram': {str(k): v for k, v in sorted(Counter(map(int, clone_sizes)).items())},
            'no_new_clone_filter_applied': True, 'unreleased_barcode_completeness_verified': False,
            'library_name_partition_is_verified_biological_cohort': False,
            'libraries': libraries, 'groups': groups, 'conditional_pairs': pairs, 'partition_overlap': overlap}
