"""Frozen source-only starts and matched alignment controls."""
import hashlib
import numpy as np
from emfm.models.coherent_reference_cone import CoherentReferenceCone, fit_coherent_reference
from emfm.models.context_deconvolution import relative_alignment


def fit_shared(counts, baseline, reference, method, plan, identity):
    mode = 'simplex' if 'simplex' in method else 'affine'
    aligned = relative_alignment(reference, 1) if 'permuted' in method else reference
    model = CoherentReferenceCone(counts, baseline, aligned, mode=mode)
    seed = int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+identity).encode()).digest()[:8], 'big')
    random = np.random.default_rng(seed)
    starts = [(np.full(model.types, 1/model.types), model.context.anchor.copy())]
    for _ in range(plan['shared_starts']-1):
        starts.append((random.dirichlet(np.ones(model.types)), model.from_reference_coordinates(random.dirichlet(np.ones(reference.shape[2])))))
    return fit_coherent_reference(model, starts, solver='em' if method.endswith('_em') else 'direct', **plan['shared_fit_settings'])
