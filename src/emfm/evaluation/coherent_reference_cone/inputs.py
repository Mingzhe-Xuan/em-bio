"""Complete actual groups supply contrasts; every source supplies the baseline."""
import numpy as np
from emfm.evaluation.affine_reference_cone.native import source_profiles


def complete_group_profiles(task, groups, pseudocount):
    reference, baseline, pooling, audit = source_profiles(task, groups, pseudocount)
    actual = audit['actual_groups_by_type']
    common = sorted(set.intersection(*(set(g) for g in actual)))
    if common:
        aligned = np.stack([reference[:, k, [actual[k].index(g) for g in common]] for k in range(len(actual))], axis=1)
    else:
        # A zero contrast retains the original pooled estimator without inventing a group.
        aligned = baseline[:, :, None].copy()
    return reference, baseline, pooling, aligned, {**audit, 'complete_aligned_groups': common,
        'no_complete_group_fixed_baseline': not common, 'duplicate_padding_used_as_alignment': False,
        'all_actual_sources_retained_in_baseline': True}
