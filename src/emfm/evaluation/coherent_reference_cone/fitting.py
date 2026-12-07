"""Frozen source-only starts and matched alignment controls."""
import hashlib
import numpy as np
from emfm.models.coherent_reference_cone import CoherentReferenceCone, fit_coherent_reference
from emfm.models.context_deconvolution import relative_alignment


def feasible_reference_start(model,rho):
    rho=np.asarray(rho,float);uniform=np.full(len(rho),1/len(rho))
    anchor=np.einsum('gkd,d->gk',model.actual_profiles,uniform)
    delta=np.einsum('gkd,d->gk',model.actual_profiles,rho-uniform)
    negative=delta<0
    limit=float(np.min(anchor[negative]/(-delta[negative]))) if np.any(negative) else 2.
    alpha=1. if limit>1. else .5*limit
    actual=uniform+alpha*(rho-uniform)
    return model.from_reference_coordinates(actual),{'source_line_contraction':alpha,'initial_profile_minimum':float(np.min(anchor+alpha*delta)),
        'query_counts_or_truth_used':False,'changes_statistical_family':False}


def fit_shared(counts, baseline, reference, method, plan, identity):
    mode = 'simplex' if 'simplex' in method else 'affine'
    aligned = relative_alignment(reference, 1) if 'permuted' in method else reference
    model = CoherentReferenceCone(counts, baseline, aligned, mode=mode)
    seed = int.from_bytes(hashlib.sha256((str(plan['seed'])+'|'+identity).encode()).digest()[:8], 'big')
    random = np.random.default_rng(seed)
    starts = [(np.full(model.types, 1/model.types), model.context.anchor.copy())];audits=[]
    for _ in range(plan['shared_starts']-1):
        theta=random.dirichlet(np.ones(model.types));rho=random.dirichlet(np.ones(reference.shape[2]))
        if plan.get('feasible_source_starts',False):
            x,audit=feasible_reference_start(model,rho);audits.append(audit)
        else:x=model.from_reference_coordinates(rho)
        starts.append((theta,x))
    fit=fit_coherent_reference(model, starts, solver='em' if method.endswith('_em') else 'direct', **plan['shared_fit_settings'])
    return {**fit,'feasible_source_starts':plan.get('feasible_source_starts',False),'source_start_audit':audits}
