"""Independent source replicate prediction, with observed depth offsets only."""
import numpy as np
from scipy.special import logsumexp


def source_prediction(counts_by_type, fit, *, training_exposures, labels=None):
    counts = [np.asarray(x, float) for x in counts_by_type]
    profiles = fit['profiles']
    if (len(counts) != len(profiles) or len(training_exposures) != len(counts)
            or any(x.ndim != 2 or x.shape[0] != len(fit['responsibilities']) or x.shape[1] != p.shape[1]
                   or not np.isfinite(x).all() or np.any(x < 0) or np.any(x.sum(axis=0) <= 0)
                   for x, p in zip(counts, profiles))):
        raise ValueError('Independent counts on the exact source axes required')
    scores = np.zeros_like(fit['responsibilities']); hard_loss = 0.; per_type = []
    g = np.asarray(fit['labels'] if labels is None else labels)
    if g.shape != (len(scores),) or not np.issubdtype(g.dtype, np.integer) or np.any(g < 0) or np.any(g >= scores.shape[1]):
        raise ValueError('Frozen training gene partition required')
    for x, p, training in zip(counts, profiles, training_exposures):
        training = np.asarray(training, float)
        if training.shape != (x.shape[1],) or np.any(training <= 0) or not np.isfinite(training).all():
            raise ValueError('Original positive training depth offsets required')
        shifted = p/training[None, :]*x.sum(axis=0)[None, :]
        shifted /= shifted.sum(axis=1, keepdims=True)
        local = -float(np.sum(x*np.log(shifted[g]))); hard_loss += local
        per_type.append(local/float(x.sum()))
        scores += x@np.log(shifted).T
    z = np.asarray(fit['responsibilities'])
    log_z = np.full_like(z, -np.inf); np.log(z, out=log_z, where=z>0)
    total = float(sum(x.sum() for x in counts))
    return {'hard_partition_NLL_per_RNA': hard_loss/total,
            'type_equal_hard_NLL': float(np.mean(per_type)), 'hard_NLL_by_type': per_type,
            'soft_gene_predictive_NLL_per_RNA': -float(logsumexp(log_z+scores, axis=1).sum())/total,
            'validation_RNA_total': total, 'validation_used_for_learning': False,
            'validation_total_RNA_used_only_as_observed_exposure_offset': True,
            'multinomial_coefficients_omitted_equally_for_all_methods': True}
