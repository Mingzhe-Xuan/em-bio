"""Optional derived reference batches for a singleton biological query."""
import numpy as np
from scipy import sparse

from .adapter import source_profile


def reference_anchor_batch(queries, source, types, groups, k, seed, *, count,
                           heldout_donor, allowed_donors, minimum_complete_donors=2):
    queries = np.asarray(queries, float)
    source = sparse.csr_matrix(source, dtype=float)
    types = np.asarray(types)
    groups = np.asarray(groups, str)
    allowed = set(map(str, allowed_donors))
    actual = set(groups.tolist())
    if (queries.shape != (1, source.shape[1]) or not np.isfinite(queries).all()
            or np.any(queries < 0) or queries.sum() <= 0):
        raise ValueError('One unchanged nonnegative original biological query required')
    if (len(types) != source.shape[0] or len(groups) != len(types)
            or str(heldout_donor) in actual or str(heldout_donor) in allowed or actual != allowed):
        raise ValueError('Whole query donor exclusion and exact allowed training donor groups required')
    if not isinstance(count, int) or count < 8:
        raise ValueError('A fixed batch of at least eight derived anchors required')
    masses = np.asarray(source.sum(axis=1)).ravel()
    complete = [d for d in sorted(actual) if all(np.any((groups == d) & (types == j) & (masses > 0)) for j in range(k))]
    if len(complete) < minimum_complete_donors:
        raise ValueError('Insufficient actual complete donor/type groups for derived anchors')
    profiles = {d: source_profile(source[groups == d], types[groups == d], k) for d in complete}
    rng = np.random.default_rng(int(seed) ^ 0xD55C)
    weights = rng.dirichlet(np.ones(k), size=count)
    donors = [complete[i % len(complete)] for i in range(count)]
    anchors = np.stack([profiles[d] @ w for d, w in zip(donors, weights)])
    if not np.isfinite(anchors).all() or np.any(anchors < 0) or not np.allclose(anchors.sum(axis=1), 1e6):
        raise ValueError('Derived anchor expression must retain fixed nonnegative RNA scale')
    batch = np.concatenate([queries, anchors], axis=0)
    metadata = {'enabled': True, 'original_query_rows': 1, 'derived_anchor_rows': count,
                'complete_reference_donors': complete, 'anchor_reference_donors': donors,
                'derived_rna_weights': weights.tolist(), 'heldout_donor': str(heldout_donor),
                'additional_observed_bulks': 0, 'additional_evaluation_units': 0,
                'description': 'Deterministic reference-only expected-expression mixtures; no sampling of new cells or query compositions'}
    return batch, metadata


def inference_batch(dataset, queries, source, types, groups, k, seed, protocol, audit=None):
    setting = protocol.get('biological_reference_anchors', {})
    if dataset not in setting.get('datasets', []):
        return queries, {'enabled': False, 'original_query_rows': len(queries), 'derived_anchor_rows': 0}
    if audit is None:
        raise ValueError('Original donor exclusion audit required for biological adaptation')
    return reference_anchor_batch(queries, source, types, groups, k, seed,
        count=setting['count'], heldout_donor=audit['donor'], allowed_donors=audit['source_donors'],
        minimum_complete_donors=setting['minimum_complete_donors'])
