"""Explicit prior mass on a fixed selected-gene axis."""
import numpy as np


def reference_profiles(raw, *, prior_kind, prior_mass):
    value = np.asarray(raw, float)
    if (value.ndim != 3 or min(value.shape) < 1 or not np.isfinite(value).all() or np.any(value < 0)
            or np.any(value.sum(axis=1) <= 0) or not np.isfinite(prior_mass) or prior_mass <= 0
            or prior_kind not in ('per_gene', 'total')):
        raise ValueError('Donor/gene/type counts with positive source libraries and explicit positive prior required')
    alpha = prior_mass if prior_kind == 'per_gene' else prior_mass/value.shape[1]
    selected = value+alpha
    profiles = selected/selected.sum(axis=1, keepdims=True)
    prior_total = alpha*value.shape[1]
    fraction = prior_total/(value.sum(axis=1)+prior_total)
    return profiles.mean(axis=0), {'prior_kind': prior_kind, 'declared_prior_mass': prior_mass,
                                   'per_gene_pseudocount': alpha, 'total_prior_per_source_library': prior_total,
                                   'source_library_UMIs': value.sum(axis=1), 'source_prior_fraction': fraction,
                                   'maximum_source_prior_fraction': float(fraction.max()),
                                   'equal_donor_weighting': True, 'reference_donors': value.shape[0]}
