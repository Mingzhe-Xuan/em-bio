"""Prepare references without accessing held-out donor expression."""
import numpy as np
from scipy import sparse
from scipy.special import xlogy


def paired_training_counts(counts, donors, conditions, labels, *, held_out, condition_order, type_order):
    counts = sparse.csr_matrix(counts)
    donors, conditions, labels = [np.asarray(value).astype(str) for value in (donors, conditions, labels)]
    if any(value.shape != (counts.shape[0],) for value in (donors, conditions, labels)):
        raise ValueError('Aligned cell metadata required')
    if (len(condition_order) != 2 or len(set(condition_order)) != 2 or not type_order
            or len(set(type_order)) != len(type_order) or str(held_out) not in donors):
        raise ValueError('Existing whole held-out donor, two ordered conditions and unique types required')
    training = sorted(set(donors)-{str(held_out)})
    if not training:
        raise ValueError('At least one independent training donor required')
    result = np.zeros((len(training), 2, counts.shape[1], len(type_order)), dtype=np.float64)
    sizes = np.zeros((len(training), 2, len(type_order)), dtype=np.int64)
    for d, donor in enumerate(training):
        for s, condition in enumerate(condition_order):
            for k, label in enumerate(type_order):
                index = np.flatnonzero((donors == donor) & (conditions == condition) & (labels == label))
                if not len(index):
                    raise ValueError('Every retained training donor/condition/type must have source cells')
                sizes[d, s, k] = len(index)
                result[d, s, :, k] = np.asarray(counts[index].sum(axis=0)).ravel()
    if not np.isfinite(result).all() or np.any(result < 0) or np.any(result.sum(axis=2) <= 0):
        raise ValueError('Finite nonnegative training source counts with positive libraries required')
    return result, {'training_donors': training, 'held_out_donor': str(held_out), 'source_cells': sizes.tolist()}


def choose_genes(training_counts, *, identity_genes, response_genes, minimum_total):
    value = np.asarray(training_counts, float)
    if (value.ndim != 4 or value.shape[1] != 2 or not np.isfinite(value).all() or np.any(value < 0)
            or any(type(x) is not int or x < 1 for x in (identity_genes, response_genes, minimum_total))
            or np.any(value.sum(axis=2) <= 0)):
        raise ValueError('Paired donor/condition/gene/type training counts and explicit positive selection budgets required')
    profiles = value/value.sum(axis=2, keepdims=True)
    endpoints = profiles.mean(axis=0)
    identity = endpoints.mean(axis=0)
    centre = identity.mean(axis=1, keepdims=True)
    identity_score = (xlogy(identity, np.divide(identity, centre, out=np.ones_like(identity), where=centre > 0))).sum(axis=1)
    midpoint = endpoints.mean(axis=0, keepdims=True)
    response_score = xlogy(endpoints, np.divide(endpoints, midpoint, out=np.ones_like(endpoints), where=midpoint > 0)).mean(axis=(0, 2))
    eligible = np.flatnonzero(value.sum(axis=(0, 1, 3)) >= minimum_total)
    if not len(eligible):
        raise ValueError('No training-supported genes satisfy frozen count threshold')
    def top(score, number):
        return eligible[np.argsort(-score[eligible], kind='stable')[:number]]
    selected = np.union1d(top(identity_score, identity_genes), top(response_score, response_genes))
    return selected, {'eligible_training_genes': len(eligible), 'selected_genes': len(selected),
                      'selection': 'union of training-only identity and paired-response Jensen-Shannon gene contributions',
                      'identity_budget': identity_genes, 'response_budget': response_genes, 'minimum_total': minimum_total}


def normalized_reference(training_counts, genes, *, pseudocount):
    value = np.asarray(training_counts, float)
    genes = np.asarray(genes)
    if (value.ndim != 4 or value.shape[1] != 2 or genes.ndim != 1 or not np.issubdtype(genes.dtype, np.integer)
            or len(genes) < 1 or len(set(genes.tolist())) != len(genes) or np.any(genes < 0) or np.any(genes >= value.shape[2])
            or not np.isfinite(value).all() or np.any(value < 0) or not np.isfinite(pseudocount) or pseudocount <= 0):
        raise ValueError('Valid distinct gene positions and explicit positive reference pseudocount required')
    selected = value[:, :, genes, :]+pseudocount
    normalized = selected/selected.sum(axis=2, keepdims=True)
    endpoints = normalized.mean(axis=0)
    return endpoints[0], endpoints[1]


def observed_pool(counts, source_indices, genes):
    """Sum observed cells; truth is UMI source share on exactly the selected genes."""
    matrix = sparse.csr_matrix(counts)
    genes = np.asarray(genes)
    if (genes.ndim != 1 or not np.issubdtype(genes.dtype, np.integer) or not len(genes)
            or len(np.unique(genes)) != len(genes) or np.any(genes < 0) or np.any(genes >= matrix.shape[1])
            or not source_indices):
        raise ValueError('Distinct gene axis and nonempty ordered source groups required')
    all_indices = np.concatenate([np.asarray(index) for index in source_indices])
    if (not np.issubdtype(all_indices.dtype, np.integer) or len(np.unique(all_indices)) != len(all_indices)
            or np.any(all_indices < 0) or np.any(all_indices >= matrix.shape[0]) or any(not len(index) for index in source_indices)):
        raise ValueError('Disjoint nonempty valid observed cell index groups required')
    components = np.stack([np.asarray(matrix[np.asarray(index)][:, genes].sum(axis=0)).ravel() for index in source_indices])
    if not np.isfinite(components).all() or np.any(components < 0) or np.any(components != np.floor(components)) or components.sum() <= 0:
        raise ValueError('Observed nonnegative integer source UMIs with positive total required')
    sizes = np.array([len(index) for index in source_indices])
    return components.sum(axis=0), {'UMI_source_proportions': components.sum(axis=1)/components.sum(),
                                    'cell_count_proportions': sizes/sizes.sum(), 'source_cells': sizes,
                                    'source_UMIs': components.sum(axis=1), 'generated_by_model': False}
