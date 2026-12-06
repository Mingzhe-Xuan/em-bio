"""One joint MAP fit; marginal type weights are an aggregation, never a blend."""
import numpy as np
from emfm.models.gene_context import fit_gene_context


def likelihood_seed(parents,*,types,templates,floor):
    if not np.isfinite(floor) or not 0<floor<1:raise ValueError('Explicit positive seed floor below one required')
    valid=[r for r in parents if 'joint_weights' in r and np.isfinite(r.get('negative_log_score_per_read',np.nan))]
    if not valid:raise ValueError('Feasible free joint source seed required')
    selected=min(valid,key=lambda r:(r['negative_log_score_per_read'],r['fit_id']))
    joint=np.asarray(selected['joint_weights'],float)
    if joint.shape!=(types,templates) or not np.isfinite(joint).all() or np.any(joint<0) or not np.isclose(joint.sum(),1.,rtol=0,atol=1e-8):
        raise ValueError('Aligned feasible parent joint RNA weights required')
    seed=np.maximum(joint.ravel(),floor);seed/=seed.sum()
    return seed,{'source_fit_id':selected['fit_id'],'source_negative_log_score_per_read':selected['negative_log_score_per_read'],
        'selection_uses_target_truth':False,'selection_filters_convergence':False,'positive_floor':floor,
        'maximum_joint_change_from_floor':float(np.max(np.abs(seed-joint.ravel())))}


def fit_template_gene_context(prepared,*,solver,settings=None,initial_joint_weights=None):
    fit=fit_gene_context(prepared,solver=solver,settings=settings,initial_weights=initial_joint_weights)
    joint=np.asarray(fit['weights']).copy();beta=fit['context_coefficients']
    return {**fit,'component_weights':joint,'joint_weights':joint.reshape(prepared.biological_types,prepared.templates),
        'weights':prepared.type_fractions(joint),'biological_types':prepared.biological_types,'templates':prepared.templates,
        'weight_interpretation':'Marginal type RNA-origin fraction, summing corrected reference-template source weights',
        'reference_templates_are_real_donor_identity':False,**prepared.marginal_linearized_rank(joint,beta)}
