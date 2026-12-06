"""Fit reference-template coordinates without receiving target-type observations."""
from dataclasses import replace
import numpy as np
from emfm.models.shared_program_deconvolution import ProgramReference,PreparedProgramMixture,fit_program_mixture


def fit_anchor_context(anchor_references, anchor_counts, *, solver, settings):
    references,counts=np.asarray(anchor_references,float),np.asarray(anchor_counts,float)
    if (references.ndim!=3 or counts.shape!=references.shape[:2] or min(references.shape)<1
            or not np.isfinite(references).all() or np.any(references<=0)
            or not np.allclose(references.sum(axis=0),1.,rtol=0,atol=1e-10)
            or not np.isfinite(counts).all() or np.any(counts<0) or counts.sum()<=0):
        raise ValueError('Aligned positive gene/anchor-type/template profiles and anchor counts required')
    weights=counts.sum(axis=0)/counts.sum()
    profile=np.einsum('gkd,k->gd',references,weights)
    observed=counts.sum(axis=1)
    prepared=PreparedProgramMixture(observed,ProgramReference(profile,profile))
    fit=fit_program_mixture(prepared,solver=solver,settings=replace(settings,response_bounds=(0.,0.)),initial_response=0.)
    fit['known_anchor_UMI_fractions']=weights
    fit['weight_interpretation']='Reference-template coordinates, not target donor identity or cell proportions'
    return fit


def target_profiles_by_alignment(target_references, weights):
    reference,weights=np.asarray(target_references,float),np.asarray(weights,float)
    if (reference.ndim!=2 or min(reference.shape)<1 or weights.shape!=(reference.shape[1],)
            or not np.isfinite(reference).all() or np.any(reference<=0)
            or not np.allclose(reference.sum(axis=0),1.,rtol=0,atol=1e-10)
            or not np.isfinite(weights).all() or np.any(weights<0) or not np.isclose(weights.sum(),1.,rtol=0,atol=1e-8)):
        raise ValueError('Normalized target template profiles and a valid context simplex required')
    uniform=reference.mean(axis=1)
    values={'aligned':reference@weights}
    for shift in range(1,reference.shape[1]):
        shuffled=np.roll(reference,shift,axis=1)
        if not np.allclose(shuffled.mean(axis=1),uniform,rtol=0,atol=1e-14):raise AssertionError('Marginal reference changed under label shuffle')
        values['shift_'+str(shift)]=shuffled@weights
    return values


def score_profile(counts, profile):
    counts,profile=np.asarray(counts,float),np.asarray(profile,float)
    if (counts.ndim!=1 or profile.shape!=counts.shape or not np.isfinite(counts).all() or np.any(counts<0)
            or counts.sum()<=0 or not np.isfinite(profile).all() or np.any(profile<=0)
            or not np.isclose(profile.sum(),1.,rtol=0,atol=1e-8)):
        raise ValueError('Positive observed total and positive normalized gene profile required')
    return -float((counts/counts.sum())@np.log(profile))
